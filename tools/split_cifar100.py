import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="Extract CIFAR-100 class names from training directory.")
    parser.add_argument("--root_dir", type=str, default="./data/CIFAR100", help="Path to CIFAR-100 dataset root")
    parser.add_argument("--output", type=str, default="tools/cifar100_classnames.txt", help="Output classnames file")
    args = parser.parse_args()

    train_dir = os.path.join(args.root_dir, "train")
    files = sorted(os.listdir(train_dir))
    with open(args.output, "w", encoding="utf-8") as f:
        for file in files:
            f.write(file + "\n")
    print(f"Saved {len(files)} class names to {args.output}")


if __name__ == "__main__":
    main()