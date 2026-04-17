package com.example.mtk_yolov8

import android.graphics.BitmapFactory
import android.graphics.Color
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.example.mtk_yolov8.databinding.ActivityMainBinding

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private var bottleDetector: YoloDetector? = null
    private var capDetector: YoloDetector? = null

    private val pickImage =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            uri ?: return@registerForActivityResult
            val bottleDet = bottleDetector
            val capDet    = capDetector
            if (bottleDet == null || capDet == null) {
                Toast.makeText(this, "Detectors not ready", Toast.LENGTH_SHORT).show()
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
            binding.tvResults.text = "Running inference..."
            binding.btnPick.isEnabled = false

            Thread {
                try {
                    val t0            = System.currentTimeMillis()
                    val bottleResults = bottleDet.detect(bitmap)
                    val capResults    = capDet.detect(bitmap)
                    val elapsed       = System.currentTimeMillis() - t0
                    val allDetections = bottleResults + capResults
                    val bottleCounts  = DetectionAnalyzer.analyze(bottleResults, capResults)

                    runOnUiThread {
                        binding.overlayView.setDetections(allDetections, bitmap.width, bitmap.height)
                        binding.tvResults.text = buildString {
                            appendLine("${elapsed} ms  |  bottle=${bottleResults.size}  cap=${capResults.size}")
                            appendLine("--- 瓶數統計 ---")
                            if (bottleCounts.isEmpty()) {
                                appendLine("  (無偵測結果)")
                            } else {
                                bottleCounts.forEach { (label, count) ->
                                    appendLine("  $label: $count 瓶")
                                }
                            }
                            appendLine("--- 原始偵測 ---")
                            allDetections.forEach { d ->
                                appendLine("  ${d.label}  ${"%.2f".format(d.score)}" +
                                        "  [${d.x1.toInt()},${d.y1.toInt()},${d.x2.toInt()},${d.y2.toInt()}]")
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
                val bDet = YoloDetector(
                    context    = this,
                    modelName  = "yolov8s_bottle_mtk_n6_fp32.tflite",
                    labelsName = "bottle_labels.txt",
                    boxColor   = Color.RED
                )
                val cDet = YoloDetector(
                    context    = this,
                    modelName  = "yolov8s_bottle_cap_20260417.tflite",
                    labelsName = "cap_labels.txt",
                    boxColor   = Color.GREEN
                )
                runOnUiThread {
                    bottleDetector = bDet
                    capDetector    = cDet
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
        bottleDetector?.close()
        capDetector?.close()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "MainActivity"
    }
}
