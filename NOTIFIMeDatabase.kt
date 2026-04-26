package com.notifime.core.data.db

import androidx.room.*
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase
import com.notifime.core.common.model.*
import kotlinx.coroutines.flow.Flow
import java.time.Instant

// ─────────────────────────────────────────────────────────────────────────────
// Room Database
//
// Schema design principles:
//   1. APPEND-ONLY: no UPDATE statements on core tables. Behavioral data is a log.
//      Updates mask history and corrupt the ML training set.
//   2. Separate entities for notifications and interactions — 1:N relationship.
//      A notification may have zero (ignored) or one (acted on) interaction.
//   3. All timestamps stored as Long (epoch millis) — Room has no native Instant
//      support but we provide a TypeConverter for transparent Instant ↔ Long.
//   4. Compound indexes on the most common query patterns — (package, postedAt),
//      (label, postedAt) — to keep analytics queries fast at 100K+ rows.
//   5. Version tracked with explicit Migration objects — never use
//      fallbackToDestructiveMigration() in production.
// ─────────────────────────────────────────────────────────────────────────────

@Database(
    entities = [
        NotificationEntity::class,
        UserInteractionEntity::class,
        ClassificationEntity::class,
        ModelMetadataEntity::class,
        FocusScheduleEntity::class,
    ],
    version = 1,
    exportSchema = true,   // exports JSON schema to schemas/ for version control
)
@TypeConverters(RoomTypeConverters::class)
abstract class NOTIFIMeDatabase : RoomDatabase() {
    abstract fun notificationDao(): NotificationDao
    abstract fun interactionDao(): UserInteractionDao
    abstract fun classificationDao(): ClassificationDao
    abstract fun modelMetadataDao(): ModelMetadataDao
    abstract fun focusScheduleDao(): FocusScheduleDao

    companion object {
        const val DATABASE_NAME = "notifime.db"

        // Add migrations here as the schema evolves. Never use destructive migration.
        // Example: val MIGRATION_1_2 = object : Migration(1, 2) { ... }
        val ALL_MIGRATIONS: Array<Migration> = emptyArray()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Entities
// ─────────────────────────────────────────────────────────────────────────────

@Entity(
    tableName = "notifications",
    indices = [
        Index(value = ["package_name", "posted_at"]),      // per-app timeline queries
        Index(value = ["label", "posted_at"]),              // label-filtered analytics
        Index(value = ["title_hash"]),                      // deduplication
        Index(value = ["posted_at"]),                       // global timeline
    ]
)
data class NotificationEntity(
    @PrimaryKey val id: String,
    @ColumnInfo(name = "package_name") val packageName: String,
    @ColumnInfo(name = "app_category") val appCategory: String,          // AppCategory.name
    @ColumnInfo(name = "importance") val importance: Int,
    @ColumnInfo(name = "title_hash") val titleHash: String,
    @ColumnInfo(name = "body_length") val bodyLength: Int,
    @ColumnInfo(name = "has_actions") val hasActions: Boolean,
    @ColumnInfo(name = "has_large_icon") val hasLargeIcon: Boolean,
    @ColumnInfo(name = "posted_at") val postedAt: Long,                  // epoch millis
    @ColumnInfo(name = "dismissed_at") val dismissedAt: Long? = null,
    @ColumnInfo(name = "interacted_at") val interactedAt: Long? = null,
    @ColumnInfo(name = "channel_id") val channelId: String? = null,
    @ColumnInfo(name = "group_key") val groupKey: String? = null,
    @ColumnInfo(name = "is_ongoing") val isOngoing: Boolean = false,
    @ColumnInfo(name = "label") val label: String? = null,               // NotificationLabel.name, null until classified
    @ColumnInfo(name = "label_confidence") val labelConfidence: Float? = null,
    @ColumnInfo(name = "model_version") val modelVersion: String? = null,
    @ColumnInfo(name = "was_suppressed") val wasSuppressed: Boolean = false,
)

@Entity(
    tableName = "user_interactions",
    foreignKeys = [
        ForeignKey(
            entity = NotificationEntity::class,
            parentColumns = ["id"],
            childColumns = ["notification_id"],
            onDelete = ForeignKey.CASCADE,
        )
    ],
    indices = [Index(value = ["notification_id"])]
)
data class UserInteractionEntity(
    @PrimaryKey val id: String,
    @ColumnInfo(name = "notification_id") val notificationId: String,
    @ColumnInfo(name = "interaction_type") val interactionType: String,  // InteractionType.name
    @ColumnInfo(name = "occurred_at") val occurredAt: Long,
    @ColumnInfo(name = "user_label") val userLabel: String? = null,      // manual correction
)

@Entity(
    tableName = "classifications",
    foreignKeys = [
        ForeignKey(
            entity = NotificationEntity::class,
            parentColumns = ["id"],
            childColumns = ["notification_id"],
            onDelete = ForeignKey.CASCADE,
        )
    ],
    indices = [Index(value = ["notification_id"])]
)
data class ClassificationEntity(
    @PrimaryKey val id: String,
    @ColumnInfo(name = "notification_id") val notificationId: String,
    @ColumnInfo(name = "label") val label: String,
    @ColumnInfo(name = "confidence") val confidence: Float,
    @ColumnInfo(name = "feature_vector") val featureVector: ByteArray,   // FloatArray serialized
    @ColumnInfo(name = "model_version") val modelVersion: String,
    @ColumnInfo(name = "classified_at") val classifiedAt: Long,
) {
    override fun equals(other: Any?) = other is ClassificationEntity && id == other.id
    override fun hashCode() = id.hashCode()
}

@Entity(tableName = "model_metadata")
data class ModelMetadataEntity(
    @PrimaryKey val version: String,
    @ColumnInfo(name = "accuracy_f1") val accuracyF1: Float,
    @ColumnInfo(name = "downloaded_at") val downloadedAt: Long,
    @ColumnInfo(name = "is_active") val isActive: Boolean,
    @ColumnInfo(name = "file_path") val filePath: String,
    @ColumnInfo(name = "training_sample_count") val trainingSampleCount: Int,
)

@Entity(tableName = "focus_schedules")
data class FocusScheduleEntity(
    @PrimaryKey val id: String,
    @ColumnInfo(name = "name") val name: String,
    @ColumnInfo(name = "start_hour") val startHour: Int,
    @ColumnInfo(name = "start_minute") val startMinute: Int,
    @ColumnInfo(name = "end_hour") val endHour: Int,
    @ColumnInfo(name = "end_minute") val endMinute: Int,
    @ColumnInfo(name = "active_days") val activeDays: String,          // CSV of DayOfWeek.name
    @ColumnInfo(name = "allowed_labels") val allowedLabels: String,    // CSV of NotificationLabel.name
    @ColumnInfo(name = "allowed_packages") val allowedPackages: String, // CSV of package names
    @ColumnInfo(name = "is_enabled") val isEnabled: Boolean,
)

// ─────────────────────────────────────────────────────────────────────────────
// DAOs
// ─────────────────────────────────────────────────────────────────────────────

@Dao
interface NotificationDao {

    @Insert(onConflict = OnConflictStrategy.IGNORE)
    suspend fun insert(entity: NotificationEntity)

    @Insert(onConflict = OnConflictStrategy.IGNORE)
    suspend fun insertAll(entities: List<NotificationEntity>)

    // Partial update — only update derived fields (label, timestamps)
    // We never UPDATE core event data — that would corrupt the event log.
    @Query("""
        UPDATE notifications 
        SET dismissed_at = :dismissedAt 
        WHERE id = :id AND dismissed_at IS NULL
    """)
    suspend fun updateDismissedAt(id: String, dismissedAt: Long)

    @Query("""
        UPDATE notifications 
        SET interacted_at = :interactedAt 
        WHERE id = :id AND interacted_at IS NULL
    """)
    suspend fun updateInteractedAt(id: String, interactedAt: Long)

    @Query("""
        UPDATE notifications 
        SET label = :label, label_confidence = :confidence, model_version = :modelVersion
        WHERE id = :id
    """)
    suspend fun updateClassification(id: String, label: String, confidence: Float, modelVersion: String)

    @Query("SELECT * FROM notifications WHERE id = :id")
    suspend fun getById(id: String): NotificationEntity?

    @Query("SELECT * FROM notifications ORDER BY posted_at DESC LIMIT :limit OFFSET :offset")
    fun getPagedTimeline(limit: Int, offset: Int): Flow<List<NotificationEntity>>

    @Query("""
        SELECT * FROM notifications 
        WHERE package_name = :packageName 
        ORDER BY posted_at DESC 
        LIMIT :limit
    """)
    fun getByPackage(packageName: String, limit: Int = 500): Flow<List<NotificationEntity>>

    @Query("""
        SELECT * FROM notifications 
        WHERE posted_at >= :fromEpoch AND posted_at <= :toEpoch
        ORDER BY posted_at DESC
    """)
    fun getInRange(fromEpoch: Long, toEpoch: Long): Flow<List<NotificationEntity>>

    // Analytics query — per-app counts grouped by label
    @Query("""
        SELECT package_name, label, COUNT(*) as count
        FROM notifications
        WHERE posted_at >= :fromEpoch
        GROUP BY package_name, label
        ORDER BY count DESC
    """)
    fun getLabelCountsByApp(fromEpoch: Long): Flow<List<AppLabelCount>>

    // Analytics — hourly distribution for heatmap
    @Query("""
        SELECT 
            CAST(strftime('%H', datetime(posted_at/1000, 'unixepoch')) AS INTEGER) as hour,
            COUNT(*) as count
        FROM notifications
        WHERE posted_at >= :fromEpoch
        GROUP BY hour
        ORDER BY hour
    """)
    fun getHourlyDistribution(fromEpoch: Long): Flow<List<HourCount>>

    // Sync queue — events pending upload to cloud pipeline (anonymized)
    @Query("""
        SELECT * FROM notifications 
        WHERE model_version IS NOT NULL
        AND id NOT IN (SELECT notification_id FROM sync_queue)
        ORDER BY posted_at ASC
        LIMIT 500
    """)
    suspend fun getPendingSyncBatch(): List<NotificationEntity>

    @Query("SELECT COUNT(*) FROM notifications WHERE posted_at >= :fromEpoch")
    suspend fun getCountSince(fromEpoch: Long): Int

    @Query("DELETE FROM notifications WHERE posted_at < :beforeEpoch")
    suspend fun deleteOlderThan(beforeEpoch: Long): Int
}

@Dao
interface UserInteractionDao {
    @Insert(onConflict = OnConflictStrategy.IGNORE)
    suspend fun insert(entity: UserInteractionEntity)

    @Query("""
        SELECT * FROM user_interactions 
        WHERE notification_id = :notificationId
    """)
    suspend fun getForNotification(notificationId: String): List<UserInteractionEntity>

    @Query("""
        SELECT interaction_type, COUNT(*) as count 
        FROM user_interactions
        WHERE occurred_at >= :fromEpoch
        GROUP BY interaction_type
    """)
    fun getInteractionCounts(fromEpoch: Long): Flow<List<InteractionCount>>
}

@Dao
interface ClassificationDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(entity: ClassificationEntity)

    @Query("SELECT * FROM classifications WHERE notification_id = :notificationId")
    suspend fun getForNotification(notificationId: String): ClassificationEntity?
}

@Dao
interface ModelMetadataDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(entity: ModelMetadataEntity)

    @Query("SELECT * FROM model_metadata WHERE is_active = 1 LIMIT 1")
    suspend fun getActiveModel(): ModelMetadataEntity?

    @Query("SELECT * FROM model_metadata ORDER BY downloaded_at DESC")
    fun getAllModels(): Flow<List<ModelMetadataEntity>>

    @Query("UPDATE model_metadata SET is_active = 0")
    suspend fun deactivateAll()

    @Transaction
    suspend fun activateModel(version: String) {
        deactivateAll()
        setActive(version)
    }

    @Query("UPDATE model_metadata SET is_active = 1 WHERE version = :version")
    suspend fun setActive(version: String)
}

@Dao
interface FocusScheduleDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(entity: FocusScheduleEntity)

    @Query("SELECT * FROM focus_schedules ORDER BY name ASC")
    fun getAll(): Flow<List<FocusScheduleEntity>>

    @Query("SELECT * FROM focus_schedules WHERE is_enabled = 1")
    fun getEnabled(): Flow<List<FocusScheduleEntity>>

    @Query("DELETE FROM focus_schedules WHERE id = :id")
    suspend fun delete(id: String)
}

// ─────────────────────────────────────────────────────────────────────────────
// Query result POJOs
// ─────────────────────────────────────────────────────────────────────────────

data class AppLabelCount(
    @ColumnInfo(name = "package_name") val packageName: String,
    @ColumnInfo(name = "label") val label: String?,
    @ColumnInfo(name = "count") val count: Int,
)

data class HourCount(
    @ColumnInfo(name = "hour") val hour: Int,
    @ColumnInfo(name = "count") val count: Int,
)

data class InteractionCount(
    @ColumnInfo(name = "interaction_type") val interactionType: String,
    @ColumnInfo(name = "count") val count: Int,
)

// ─────────────────────────────────────────────────────────────────────────────
// TypeConverters
// ─────────────────────────────────────────────────────────────────────────────

class RoomTypeConverters {
    @TypeConverter
    fun longToInstant(value: Long?): Instant? = value?.let { Instant.ofEpochMilli(it) }

    @TypeConverter
    fun instantToLong(instant: Instant?): Long? = instant?.toEpochMilli()

    @TypeConverter
    fun floatArrayToBytes(array: FloatArray): ByteArray {
        val buffer = java.nio.ByteBuffer.allocate(array.size * Float.SIZE_BYTES)
        array.forEach { buffer.putFloat(it) }
        return buffer.array()
    }

    @TypeConverter
    fun bytesToFloatArray(bytes: ByteArray): FloatArray {
        val buffer = java.nio.ByteBuffer.wrap(bytes)
        return FloatArray(bytes.size / Float.SIZE_BYTES) { buffer.float }
    }
}
