package com.example.mtk_yolov8

object DetectionAnalyzer {

    /**
     * Groups cap detections by overlap, matches each group to the best-IoU bottle,
     * and returns a sorted map of bottle label → cap count.
     * Falls back to direct bottle counting when either list is empty.
     */
    fun analyze(bottleDetections: List<Detection>, capDetections: List<Detection>): Map<String, Int> {
        if (capDetections.isEmpty() || bottleDetections.isEmpty()) {
            return bottleDetections.groupingBy { it.label }.eachCount().toSortedMap()
        }

        val capGroups = groupOverlappingBboxes(capDetections)
        val counts = mutableMapOf<String, Int>()

        for (groupIndices in capGroups) {
            val gx1 = groupIndices.minOf { capDetections[it].x1 }
            val gy1 = groupIndices.minOf { capDetections[it].y1 }
            val gx2 = groupIndices.maxOf { capDetections[it].x2 }
            val gy2 = groupIndices.maxOf { capDetections[it].y2 }

            var bestIou = 0f
            var bestLabel: String? = null
            for (bottle in bottleDetections) {
                val score = iou(gx1, gy1, gx2, gy2, bottle.x1, bottle.y1, bottle.x2, bottle.y2)
                if (score > bestIou) {
                    bestIou = score
                    bestLabel = bottle.label
                }
            }

            if (bestLabel != null) {
                counts[bestLabel] = (counts[bestLabel] ?: 0) + groupIndices.size
            }
        }

        return counts.toSortedMap()
    }

    // Union-Find: groups detections whose bboxes have any overlap (IoU > 0)
    private fun groupOverlappingBboxes(detections: List<Detection>): List<List<Int>> {
        val n = detections.size
        val parent = IntArray(n) { it }

        fun find(x: Int): Int {
            var cur = x
            while (parent[cur] != cur) {
                parent[cur] = parent[parent[cur]]
                cur = parent[cur]
            }
            return cur
        }

        for (i in 0 until n) {
            for (j in i + 1 until n) {
                val a = detections[i]
                val b = detections[j]
                if (iou(a.x1, a.y1, a.x2, a.y2, b.x1, b.y1, b.x2, b.y2) > 0f) {
                    parent[find(i)] = find(j)
                }
            }
        }

        val groups = mutableMapOf<Int, MutableList<Int>>()
        for (i in 0 until n) {
            groups.getOrPut(find(i)) { mutableListOf() }.add(i)
        }
        return groups.values.toList()
    }

    private fun iou(
        ax1: Float, ay1: Float, ax2: Float, ay2: Float,
        bx1: Float, by1: Float, bx2: Float, by2: Float
    ): Float {
        val ix1  = maxOf(ax1, bx1)
        val iy1  = maxOf(ay1, by1)
        val ix2  = minOf(ax2, bx2)
        val iy2  = minOf(ay2, by2)
        val inter = maxOf(0f, ix2 - ix1) * maxOf(0f, iy2 - iy1)
        if (inter == 0f) return 0f
        val areaA = (ax2 - ax1) * (ay2 - ay1)
        val areaB = (bx2 - bx1) * (by2 - by1)
        return inter / (areaA + areaB - inter + 1e-6f)
    }
}
