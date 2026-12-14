package it.unitesi.coachingkg.mobile

import android.content.Context
import android.graphics.Bitmap
import android.os.Handler
import android.os.HandlerThread
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.components.containers.Landmark
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import it.unitesi.coachingkg.core.model.PoseFrame
import it.unitesi.coachingkg.core.model.PoseLandmark3D
import java.util.concurrent.CountDownLatch

class MediaPipePoseLandmarker(
    context: Context,
    modelAssetPath: String = "pose_landmarker_heavy.task"
) : AutoCloseable {
    // MediaPipe createFromOptions() requires a Looper on the calling thread.
    // HandlerThread provides one; VIDEO-mode detectForVideo() is synchronous
    // and may be called from any thread after creation.
    private val handlerThread = HandlerThread("mediapipe-worker").also { it.start() }
    private val poseLandmarker: PoseLandmarker

    init {
        val options = PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(
                BaseOptions.builder()
                    .setModelAssetPath(modelAssetPath)
                    .build()
            )
            .setRunningMode(RunningMode.VIDEO)
            .setNumPoses(1)
            .build()

        val latch = CountDownLatch(1)
        var created: PoseLandmarker? = null
        Handler(handlerThread.looper).post {
            created = PoseLandmarker.createFromOptions(context, options)
            latch.countDown()
        }
        latch.await()
        poseLandmarker = created!!
    }

    fun detect(bitmap: Bitmap, timestampMs: Long): PoseFrame? {
        val image = BitmapImageBuilder(bitmap).build()
        val result = poseLandmarker.detectForVideo(image, timestampMs) ?: return null
        return result.toPoseFrame()
    }

    override fun close() {
        poseLandmarker.close()
        handlerThread.quitSafely()
    }

    private fun PoseLandmarkerResult.toPoseFrame(): PoseFrame? {
        val world = worldLandmarks()
        val image = landmarks()
        if (world.isEmpty() || image.isEmpty()) {
            return null
        }
        return PoseFrame(
            worldLandmarks = world.first().map { landmark -> landmark.toCoreLandmark() },
            imageLandmarks = image.first().map { landmark -> landmark.toCoreNormalizedLandmark() }
        )
    }

    private fun Landmark.toCoreLandmark(): PoseLandmark3D {
        return PoseLandmark3D(
            x = x().toDouble(),
            y = y().toDouble(),
            z = z().toDouble(),
            visibility = visibility().orElse(0f).toDouble()
        )
    }

    private fun NormalizedLandmark.toCoreNormalizedLandmark(): PoseLandmark3D {
        return PoseLandmark3D(
            x = x().toDouble(),
            y = y().toDouble(),
            z = z().toDouble(),
            visibility = visibility().orElse(0f).toDouble()
        )
    }
}
