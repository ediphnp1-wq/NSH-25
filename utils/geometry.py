from models.domain import FreeBox, Placement


def overlap_1d(a0: int, a1: int, b0: int, b1: int) -> bool:
    return max(a0, b0) < min(a1, b1)


def overlap_3d(a: Placement, x: int, y: int, z: int, w: int, h: int, d: int) -> bool:
    return (
        overlap_1d(a.x, a.x + a.w, x, x + w)
        and overlap_1d(a.y, a.y + a.h, y, y + h)
        and overlap_1d(a.z, a.z + a.d, z, z + d)
    )


def fits_in_box(box: FreeBox, w: int, h: int, d: int) -> bool:
    return w <= box.w and h <= box.h and d <= box.d


def intersects_xy(a: Placement, b: Placement) -> bool:
    return overlap_1d(a.x, a.x + a.w, b.x, b.x + b.w) and overlap_1d(a.y, a.y + a.h, b.y, b.y + b.h)
