"""ShapeNet-ViPC completion metrics in normalized coordinates.

EGIInet Eq. (11) and XMFnet L2_ChamferEval_1000 use the sum of
directional squared-distance means. Their F-score compares squared
nearest-neighbor distances directly against 0.001.
"""

from metrics.CD.fscore import fscore


POINTS = 2048
FSCORE_THRESHOLD = 0.001
CD_TABLE_SCALE = 1000


def squared_distances(prediction, target):
    # Match the squared coordinate differences used by the ViPC Chamfer kernel.
    distances = (prediction[:, :, None, 0] - target[:, None, :, 0]).square_()
    for axis in (1, 2):
        distances.add_((prediction[:, :, None, axis] - target[:, None, :, axis]).square_())
    return distances


def metrics_from_distances(pred_dist, target_dist, threshold=FSCORE_THRESHOLD):
    score, precision, recall = fscore(pred_dist, target_dist, threshold)
    return {
        'cd_l2': pred_dist.mean(dim=1) + target_dist.mean(dim=1),
        'precision': precision,
        'recall': recall,
        'f_score': score,
    }
