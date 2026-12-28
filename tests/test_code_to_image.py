"""Conversion of a code file to an image: size of the image, and restoring the bytes of the file."""

import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "work_tools", "evaluation", "predict_code"))

from transformCodeToImage import code_to_image, process_single_code  # noqa: E402

LINE = b'System.out.println("caf\xc3\xa9");\n'


class CodeToImageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def write(self, size, name="Example.java"):
        code = (LINE * (size // len(LINE) + 1))[:size]
        path = os.path.join(self.folder, name)
        with open(path, "wb") as file:
            file.write(code)
        return path, code

    def test_bytes_can_be_restored(self):
        # 3072 bytes fill 32 x 32 pixels exactly, the others need black pixels at the end.
        for size in (193, 1000, 3071, 3072, 3073, 9999):
            with self.subTest(size=size):
                path, code = self.write(size)
                pixels = np.asarray(code_to_image(path)["image"]).tobytes()
                self.assertEqual(pixels[:size], code)
                self.assertEqual(pixels[size:], bytes(len(pixels) - size))

    def test_three_bytes_are_one_pixel(self):
        path, code = self.write(1000)
        image = code_to_image(path)["image"]
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.getpixel((0, 0)), tuple(code[:3]))
        self.assertEqual(image.getpixel((1, 0)), tuple(code[3:6]))
        self.assertEqual(image.getpixel((0, 1)), tuple(code[96:99]))

    def test_low_images_are_made_square(self):
        self.assertEqual(code_to_image(self.write(1000)[0])["image"].size, (32, 32))
        self.assertEqual(code_to_image(self.write(9999)[0])["image"].size, (32, 105))

    def test_two_rows_are_too_small(self):
        self.assertEqual(code_to_image(self.write(192)[0])["state"], "bad")
        self.assertEqual(code_to_image(self.write(193)[0])["state"], "good")

    def test_width_depends_on_the_size_of_the_file(self):
        for size, width in ((9999, 32), (10000, 64), (30000, 128), (60000, 256)):
            with self.subTest(size=size):
                path, _ = self.write(size)
                self.assertEqual(process_single_code((path, 2, self.folder, set()))["width"], width)
                # The prediction script calls code_to_image without a width.
                self.assertEqual(code_to_image(path)["image"].width, width)


if __name__ == "__main__":
    unittest.main()
