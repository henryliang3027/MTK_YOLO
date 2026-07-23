package com.example.mtk_yolov8

import android.graphics.BitmapFactory
import android.graphics.Color
import android.os.Bundle
import android.provider.OpenableColumns
import android.util.Log
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.example.mtk_yolov8.databinding.ActivityMainBinding

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private var cocoDetector: YoloDetector? = null
    private var boxDetector: YoloDetector? = null
    private var medicalDetector: YoloDetector? = null
    private var foodServiceDetector: YoloDetector? = null
    private var wardObjectDetector: YoloDetector? = null

    private val pickImage =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            uri ?: return@registerForActivityResult
            val fileName = contentResolver.query(uri, null, null, null, null)?.use { cursor ->
                val col = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                cursor.moveToFirst()
                if (col >= 0) cursor.getString(col) else uri.lastPathSegment
            } ?: uri.lastPathSegment ?: "unknown"

            val det = when (fileName) {
                "1000000059.png" -> cocoDetector
                "1000000061.png" -> boxDetector
                "1000000062.jpg" -> foodServiceDetector
                "1000000063.jpg" -> foodServiceDetector
                "1000000082.jpg" -> wardObjectDetector
                "1000000066.jpg" -> wardObjectDetector
                else             -> medicalDetector
            }
            if (det == null) {
                Toast.makeText(this, "Unsupported file: $fileName", Toast.LENGTH_SHORT).show()
                return@registerForActivityResult
            }

            val bitmap = contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it)
            } ?: run {
                Toast.makeText(this, "Failed to decode image", Toast.LENGTH_SHORT).show()
                return@registerForActivityResult
            }

            binding.imageView.setImageBitmap(bitmap)
            binding.overlayView.setDetections(emptyList(), 1, 1)
            binding.tvResults.text = "[$fileName] Running inference..."
            binding.btnPick.isEnabled = false

            Thread {
                try {
                    val t0      = System.currentTimeMillis()
                    val raw     = det.detect(bitmap)
                    val elapsed = System.currentTimeMillis() - t0
                    val results = if (det === boxDetector) {
                        raw.map { d ->
                            if ((d.y1 + d.y2) / 2f > 500f)
                                d.copy(label = "異常物件", color = Color.RED)
                            else d
                        }
                    } else raw

                    runOnUiThread {
                        binding.overlayView.setDetections(results, bitmap.width, bitmap.height)
                        binding.tvResults.text = buildString {
                            appendLine("[$fileName]  ${elapsed} ms  |  detections=${results.size}")
//                            appendLine("${elapsed} ms  |  detections=${results.size}")
//                            results.forEach { d ->
//                                appendLine("  ${d.label} ${"%.2f".format(d.score)}" +
//                                        " [${d.x1.toInt()},${d.y1.toInt()},${d.x2.toInt()},${d.y2.toInt()}]")
//                            }

                            results.forEach { d ->
                                appendLine("  ${d.label} ${"%.2f".format(d.score)}")
                            }
                        }
                        binding.btnPick.isEnabled = true
                    }
                } catch (e: Exception) {
                    Log.e(TAG, "Inference failed", e)
                    runOnUiThread {
                        binding.tvResults.text = "Error: ${e.message}"
                        binding.btnPick.isEnabled = true
                    }
                }
            }.start()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        ViewCompat.setOnApplyWindowInsetsListener(binding.scrollResults) { view, insets ->
            val navBar = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(view.paddingLeft, view.paddingTop, view.paddingRight, navBar.bottom)
            insets
        }

        binding.btnPick.isEnabled = false
        binding.tvResults.text = "Loading models..."

        Thread {
            try {
                val coco = YoloDetector(
                    context    = this,
                    modelName  = "yolov8s.tflite",
                    labelsName = "coco.txt",
                    boxColor   = Color.RED
                )
                val box = YoloDetector(
                    context    = this,
                    modelName  = "yolov8s_box_20260708.tflite",
                    labelsName = "box.txt",
                    boxColor   = Color.GREEN
                )
                val medical = YoloDetector(
                    context    = this,
                    modelName  = "yolov8s_medical_640.tflite",
                    labelsName = "medical_labels.txt",
                    boxColor   = Color.RED
                )
                val foodService = YoloDetector(
                    context    = this,
                    modelName  = "yolov8_food_service.tflite",
                    labelsName = "food_services_labels.txt",
                    boxColor   = Color.RED
                )
                val wardService = YoloDetector(
                    context    = this,
                    modelName  = "yolov8s_ward_object.tflite",
                    labelsName = "ward_object_labels.txt",
                    boxColor   = Color.RED
                )
                runOnUiThread {
                    cocoDetector    = coco
                    boxDetector     = box
                    medicalDetector = medical
                    foodServiceDetector = foodService
                    wardObjectDetector = wardService
                    binding.btnPick.isEnabled = true
                    binding.tvResults.text = "Ready. Pick an image to run detection."
                }
            } catch (e: Exception) {
                Log.e(TAG, "Detector init failed", e)
                runOnUiThread {
                    binding.tvResults.text = "Init failed: ${e.message}"
                }
            }
        }.start()

        binding.btnPick.setOnClickListener {
            pickImage.launch("image/*")
        }
    }

    override fun onDestroy() {
        cocoDetector?.close()
        boxDetector?.close()
        medicalDetector?.close()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "MainActivity"
    }
}
