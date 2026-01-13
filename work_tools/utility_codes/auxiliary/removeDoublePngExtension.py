import os


def fix_double_png_in_filenames(root_dir):
    changed_files = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if ".png.png" in filename:
                old_path = os.path.join(dirpath, filename)
                new_filename = filename.replace(".png.png", ".png")
                new_path = os.path.join(dirpath, new_filename)
                os.rename(old_path, new_path)
                changed_files.append(new_path)
    return changed_files


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Fix double .png in filenames recursively."
    )
    parser.add_argument("directory", help="Root directory to search")
    parser.add_argument(
        "--output", help="File to save changed filenames", default="changed_files.txt"
    )
    args = parser.parse_args()

    changed = fix_double_png_in_filenames(args.directory)
    with open(args.output, "w", encoding="utf-8") as f:
        for fname in changed:
            f.write(fname + "\n")
    print(f"Renamed {len(changed)} files. List saved to {args.output}")


if __name__ == "__main__":
    main()
