"""Symlink and Windows junction detection across supported Python versions."""

import stat


def is_link(path):
    if path.is_symlink():
        return True
    try:
        facts = path.lstat()
    except FileNotFoundError:
        return False
    # Path.is_junction arrived in Python 3.12. Windows lstat exposes the
    # mount-point reparse tag on earlier supported versions as well.
    mount_point_tag = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)
    return mount_point_tag is not None and getattr(facts, "st_reparse_tag", None) == mount_point_tag
