"""Separate CASIA evaluation entry point; validation selects the threshold."""
import argparse
from train import final_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-root')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    final_evaluation(args.checkpoint, args.data_root, args.device)


if __name__ == '__main__':
    main()
