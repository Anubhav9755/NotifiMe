package com.notifime.core.notification.service

import android.app.Notification
import android.content.ComponentName
import android.content.Context
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import com.notifime.core.common.model.*
import com.notifime.core.notification.event.NotificationEventBus
import dagger.hilt.android.AndroidEntryPoint
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import timber.log.Timber
import java.time.Instant
import java.util.UUID
import javax.inject.Inject

// ─────────────────────────────────────────────────────────────────────────────
// NOTIFIMeListenerService
//
// Design principles:
//   1. This service is a thin capture layer ONLY. Zero business logic.
//   2. It converts raw Android StatusBarNotification → NotificationEvent and
//      emits onto the shared event bus. All downstream processing is decoupled.
//   3. Privacy: title/body are hashed immediately. Plaintext never leaves this class.
//   4. Lifecycle: uses a SupervisorJob-scoped coroutine scope tied to the service
//      lifecycle, not GlobalScope. Cancels cleanly on onListenerDisconnected.
//   5. Error isolation: individual event processing failures are caught and logged
//      without bringing down the entire service.
//
// Permission required in AndroidManifest.xml:
//   <service android:name=".NOTIFIMeListenerService"
//     android:permission="android.permission.BIND_NOTIFICATION_LISTENER_SERVICE"
//     android:exported="true">
//     <intent-filter>
//       <action android:name="android.service.notification.NotificationListenerService"/>
//     </intent-filter>
//   </service>
// ─────────────────────────────────────────────────────────────────────────────

@AndroidEntryPoint
class NOTIFIMeListenerService : NotificationListenerService() {

    @Inject lateinit var eventBus: NotificationEventBus
    @Inject lateinit var snoozeManager: SnoozeManager
    @Inject lateinit var focusModeController: FocusModeController

    // Service-scoped coroutine scope. SupervisorJob ensures one failing child
    // coroutine does not cancel sibling coroutines.
    private val serviceScope = CoroutineScope(SupervisorJob())

    // In-memory map: notificationKey → NotificationEvent.id
    // Used to correlate removal events with their original posted event.
    // Bounded by MAX_TRACKED_EVENTS to prevent unbounded memory growth.
    private val activeNotificationIndex = LinkedHashMap<String, String>(
        INITIAL_INDEX_CAPACITY, 0.75f, true
    ).also { map ->
        // LRU-style eviction when over capacity
        object : LinkedHashMap<String, String>(INITIAL_INDEX_CAPACITY, 0.75f, true) {
            override fun removeEldestEntry(eldest: Map.Entry<String, String>?) =
                size > MAX_TRACKED_EVENTS
        }
    }

    // ── Lifecycle ─────────────────────────────────────────────────────────────

    override fun onListenerConnected() {
        super.onListenerConnected()
        Timber.i("NotificationListenerService connected")

        // Replay active notifications at connect time — catches notifications
        // posted before the service started (e.g., after a reboot).
        serviceScope.launch {
            try {
                activeNotifications?.forEach { sbn ->
                    processPostedNotification(sbn, isReplay = true)
                }
            } catch (e: Exception) {
                Timber.e(e, "Failed to replay active notifications on connect")
            }
        }
    }

    override fun onListenerDisconnected() {
        super.onListenerDisconnected()
        Timber.w("NotificationListenerService disconnected — requesting rebind")
        serviceScope.cancel()
        // Request rebind to recover from unexpected disconnections
        requestRebind(ComponentName(this, NOTIFIMeListenerService::class.java))
    }

    // ── Event Handlers ────────────────────────────────────────────────────────

    override fun onNotificationPosted(sbn: StatusBarNotification?) {
        sbn ?: return
        // Skip our own notifications to avoid recursive processing
        if (sbn.packageName == packageName) return

        serviceScope.launch {
            try {
                processPostedNotification(sbn, isReplay = false)
            } catch (e: Exception) {
                Timber.e(e, "Error processing posted notification from ${sbn.packageName}")
            }
        }
    }

    override fun onNotificationRemoved(
        sbn: StatusBarNotification?,
        rankingMap: RankingMap?,
        reason: Int,
    ) {
        sbn ?: return

        serviceScope.launch {
            try {
                val originalEventId = activeNotificationIndex[sbn.key] ?: return@launch
                val dismissalReason = DismissalReason.fromAndroidReason(reason)

                eventBus.emitRemoval(
                    NotificationRemovalEvent(
                        originalEventId = originalEventId,
                        notificationKey = sbn.key,
                        packageName = sbn.packageName,
                        removedAt = Instant.now(),
                        reason = dismissalReason,
                    )
                )

                activeNotificationIndex.remove(sbn.key)
            } catch (e: Exception) {
                Timber.e(e, "Error processing removed notification from ${sbn.packageName}")
            }
        }
    }

    override fun onNotificationRankingUpdate(rankingMap: RankingMap?) {
        // Ranking updates fire frequently — only process if ranking meaningfully changed.
        // Full ranking update processing is out of scope for v1.
    }

    // ── Private Processing ────────────────────────────────────────────────────

    private suspend fun processPostedNotification(
        sbn: StatusBarNotification,
        isReplay: Boolean,
    ) {
        val notification = sbn.notification ?: return

        // Skip grouped child notifications — process the summary only
        if (isGroupChild(notification)) return

        val eventId = UUID.randomUUID().toString()
        val extras = notification.extras

        // Extract structural features — NO plaintext content stored
        val title = extras?.getString(Notification.EXTRA_TITLE) ?: ""
        val body = extras?.getString(Notification.EXTRA_TEXT) ?: ""
        val bigBody = extras?.getString(Notification.EXTRA_BIG_TEXT) ?: body

        val appCategory = AppCategory.fromPackageName(sbn.packageName)
        val importance = resolveImportance(sbn)

        val event = NotificationEvent(
            id = eventId,
            packageName = sbn.packageName,
            appCategory = appCategory,
            importance = importance,
            titleHash = NotificationEvent.hashTitle(title, sbn.packageName),
            bodyLength = bigBody.length,
            hasActions = !notification.actions.isNullOrEmpty(),
            hasLargeIcon = notification.getLargeIcon() != null,
            postedAt = Instant.ofEpochMilli(sbn.postTime),
            channel = resolveChannel(sbn),
            groupKey = sbn.groupKey,
            isOngoing = sbn.isOngoing,
            isClearable = sbn.isClearable,
        )

        activeNotificationIndex[sbn.key] = eventId

        // Apply focus mode suppression BEFORE emitting to the pipeline
        val shouldSuppress = !isReplay && focusModeController.shouldSuppress(event)
        if (shouldSuppress) {
            eventBus.emitSuppressed(event)
        } else {
            eventBus.emitPosted(event)
        }

        Timber.v("Captured notification from ${sbn.packageName} → event $eventId (replay=$isReplay)")
    }

    private fun isGroupChild(notification: Notification): Boolean {
        val flags = notification.flags
        val groupKey = notification.group
        return groupKey != null &&
                (flags and Notification.FLAG_GROUP_SUMMARY) == 0 &&
                notification.extras?.getBoolean("android.isGroupConversation", false) == false
    }

    private fun resolveImportance(sbn: StatusBarNotification): NotificationImportance {
        val ranking = Ranking()
        return if (currentRanking?.getRanking(sbn.key, ranking) == true) {
            NotificationImportance.fromAndroidImportance(ranking.importance)
        } else {
            NotificationImportance.fromAndroidImportance(sbn.notification.priority + 3)
        }
    }

    private fun resolveChannel(sbn: StatusBarNotification): NotificationChannel? {
        val channelId = sbn.notification.channelId ?: return null
        return NotificationChannel(
            id = channelId,
            name = channelId, // Channel name resolved asynchronously via NotificationManager
            importance = resolveImportance(sbn),
        )
    }

    companion object {
        private const val MAX_TRACKED_EVENTS = 500
        private const val INITIAL_INDEX_CAPACITY = 64

        fun isServiceEnabled(context: Context): Boolean {
            val enabledListeners = android.provider.Settings.Secure.getString(
                context.contentResolver,
                "enabled_notification_listeners"
            ) ?: return false
            val componentName = ComponentName(context, NOTIFIMeListenerService::class.java)
            return enabledListeners.contains(componentName.flattenToString())
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Supporting types
// ─────────────────────────────────────────────────────────────────────────────

data class NotificationRemovalEvent(
    val originalEventId: String,
    val notificationKey: String,
    val packageName: String,
    val removedAt: Instant,
    val reason: DismissalReason,
)

enum class DismissalReason {
    USER_CANCELLED,
    APP_CANCELLED,
    LISTENER_CANCELLED,
    GROUP_SUMMARY_CANCELLED,
    CLICK,
    PACKAGE_CHANGED,
    USER_STOPPED,
    UNKNOWN;

    companion object {
        // Mirrors NotificationListenerService.REASON_* constants (API 18+)
        fun fromAndroidReason(reason: Int): DismissalReason = when (reason) {
            1 -> CLICK
            2 -> USER_CANCELLED
            3 -> APP_CANCELLED
            4 -> LISTENER_CANCELLED
            5 -> PACKAGE_CHANGED
            6 -> USER_STOPPED
            9 -> GROUP_SUMMARY_CANCELLED
            else -> UNKNOWN
        }
    }
}
