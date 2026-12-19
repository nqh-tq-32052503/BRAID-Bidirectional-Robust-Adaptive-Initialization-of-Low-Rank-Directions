import argparse
import os
import os.path as osp


def split_func(root_dir: str, tools_dir: str, mode: str):
    mode_dir = osp.join(root_dir, mode)
    os.makedirs(mode_dir, exist_ok=True)
    split_file = osp.join(tools_dir, f"sdomain_{mode}.txt")
    with open(split_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for line in lines:
        rel_path, label = line.strip("\n").split(" ")
        src_path = osp.realpath(osp.join(root_dir, rel_path))
        assert osp.exists(src_path), f"Missing source file: {src_path}"
        class_dir = osp.realpath(osp.join(mode_dir, label.zfill(3)))
        if not osp.exists(class_dir):
            os.mkdir(class_dir)
        file_name = osp.basename(src_path)
        dst_path = osp.join(class_dir, file_name)
        os.symlink(src_path, dst_path)


def main():
    parser = argparse.ArgumentParser(description="Prepare SDomainNet train/val directory structure.")
    parser.add_argument("--root_dir", type=str, default="./data/SDomainNet", help="Path to uncompressed DomainNet root")
    parser.add_argument("--tools_dir", type=str, default="./tools", help="Path to tools directory containing split lists")
    args = parser.parse_args()

    split_func(args.root_dir, args.tools_dir, "train")
    split_func(args.root_dir, args.tools_dir, "val")


if __name__ == "__main__":
    main()