from .fscore import fscore

__all__ = ['cd', 'fscore']


def __getattr__(name):
    if name == 'cd':
        from .chamfer3D.dist_chamfer_3D import chamfer_3DDist
        return chamfer_3DDist
    raise AttributeError(name)
