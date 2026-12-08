from .CD import fscore

__all__ = ['cd', 'fscore']


def __getattr__(name):
    if name == 'cd':
        from .CD import cd
        return cd
    raise AttributeError(name)
