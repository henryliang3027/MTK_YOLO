package com.example.mtk_yolov8

import android.graphics.BitmapFactory
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.example.mtk_yolov8.databinding.ActivityMainBinding

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private var detector: YoloDetector? = null

    private val pickImage =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            uri ?: return@registerForActivityResult
            val det = detector ?: run {
                Toast.makeText(this, "Detector not ready", Toast.LENGTH_SHORT).show()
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
                    val t0         = System.currentTimeMillis()
                    val detections = det.detect(bitmap)
                    val elapsed    = System.currentTimeMillis() - t0

                    runOnUiThread {
                        binding.overlayView.setDetections(detections, bitmap.width, bitmap.height)
                        binding.tvResults.text = buildString {
                            appendLine("${detections.size} objects  |  ${elapsed} ms")
                            detections.forEach { d ->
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

        binding.btnPick.isEnabled = false
        binding.tvResults.text = "Loading model..."

        // Initialize detector on a background thread to avoid blocking the UI
        Thread {
            try {
                val det = YoloDetector(this)
                runOnUiThread {
                    detector = det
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
        detector?.close()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "MainActivity"
    }
}
