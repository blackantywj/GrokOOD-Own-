"""Retain ordinary validation, then paired final-model calibration evaluation."""
from mmdet.datasets.rs_dataset import RS_Dataset
from train_with_validation_export import main as train


def main():
    assert not hasattr(RS_Dataset, '_calibration_original_evaluate')
    RS_Dataset._calibration_original_evaluate = RS_Dataset.evaluate
    try:
        train()
    finally:
        del RS_Dataset._calibration_original_evaluate


if __name__ == '__main__':
    main()
