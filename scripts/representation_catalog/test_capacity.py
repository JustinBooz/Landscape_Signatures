import unittest

from scripts.representation_catalog.capacity import estimate


class CapacityTests(unittest.TestCase):
    def test_alternatives_and_shortfall_use_one_volume(self):
        result = estimate(3, free_bytes=400000, reserve_bytes=100000, queries=3)
        self.assertEqual(result["incremental_tensor_cache_bytes_on_demand"], 0)
        layouts = result["estimates"]
        means = layouts["part_means"]
        self.assertEqual(means["payload_bytes"], 3 * 4 * 8 * 1024 * 4)
        self.assertEqual(means["max_images_by_payload_only"], 2)
        self.assertEqual(means["shortfall_bytes"], 93216)
        self.assertEqual(
            layouts["part_means_and_selected_attention"]["bytes_per_image"],
            131072 + 4 * 16 * 3 * 1094 * 4,
        )
        self.assertEqual(layouts["full_patch_tokens"]["bytes_per_image"], 17842176)
        self.assertEqual(
            layouts["all_attention_matrices"]["bytes_per_image"], 306390016
        )

    def test_below_reserve_and_invalid_sizes(self):
        result = estimate(1, free_bytes=100, reserve_bytes=101)
        self.assertFalse(result["reserve_available"])
        self.assertEqual(result["usable_bytes"], 0)
        self.assertNotIn("part_means_and_selected_attention", result["estimates"])
        for images, queries in ((1, 17), (1, -1), (0, 1), (2.5, 4), (True, 0)):
            with self.assertRaises(ValueError):
                estimate(images, free_bytes=1000, reserve_bytes=0, queries=queries)
