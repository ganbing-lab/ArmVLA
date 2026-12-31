"""SFTP-only transfer, with resumable staging and read-back verification."""
from hashlib import sha256
import json
import os
from pathlib import PurePosixPath
import stat

from .plan import BLOCK, check, stamp


def attributes(sftp, path):
    try:
        return sftp.lstat(str(path))
    except FileNotFoundError:
        return None


def ensure_folder(sftp, path):
    info = attributes(sftp, path)
    if not info:
        sftp.mkdir(str(path), mode=0o700)
        info = sftp.lstat(str(path))
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"目标不是普通目录或包含链接 · {path}")


def verify_tree(sftp, folder, items, cancel, complete):
    expected = {i.name for i in items}
    folders = {str(parent) for i in items for parent in PurePosixPath(i.name).parents}
    pending = [folder]
    while pending:
        check(cancel)
        current = pending.pop()
        for entry in sftp.listdir_attr(str(current)):
            check(cancel)
            if "/" in entry.filename or entry.filename in ("", ".", ".."):
                raise ValueError("远程目录项无效")
            path = current / entry.filename
            relative = path.relative_to(folder).as_posix()
            if relative in folders and stat.S_ISDIR(entry.st_mode):
                pending.append(path)
            elif relative in expected and stat.S_ISREG(entry.st_mode):
                expected.remove(relative)
            else:
                raise ValueError(f"远端存在额外文件或链接，请换一个名称 · {path}")
    if complete and expected:
        raise ValueError(f"远端目录内容不一致，请换一个名称 · 缺少 {min(expected)}")


def checksum(sftp, path, size, cancel, update):
    digest = sha256()
    with sftp.open(str(path), "rb") as stream:
        # Keep the number of outstanding SFTP reads and memory bounded for large videos.
        for offset in range(0, size, BLOCK * 8):
            check(cancel)
            pieces = [(i, min(BLOCK, size - i)) for i in range(offset, min(size, offset + BLOCK * 8), BLOCK)]
            for (start, length), block in zip(pieces, stream.readv(pieces), strict=True):
                check(cancel)
                if len(block) != length:
                    raise ValueError(f"远程文件长度变化 · {path}")
                digest.update(block)
                update(start + length)
    if sftp.lstat(str(path)).st_size != size:
        raise ValueError(f"远程文件大小不符 · {path}")
    return digest.hexdigest()


def upload(sftp, plan, cancel, progress):
    """Never modify a published target. Resume only content matching the approved plan."""
    check(cancel)
    target = PurePosixPath(plan.target)
    signature = json.dumps([plan.target, [(i.name, i.digest) for i in plan.items]]).encode()
    stage = target.with_name(".symarm-" + sha256(signature).hexdigest()[:32] + ".part")
    for folder in reversed(target.parents):
        if folder != PurePosixPath("/"):
            check(cancel)
            ensure_folder(sftp, folder)

    published = attributes(sftp, target) is not None
    base = target if published else stage
    ensure_folder(sftp, base)
    verify_tree(sftp, base, plan.items, cancel, published)
    total, done, sent = plan.total, 0, 0
    ready = {base}
    for item in plan.items:
        check(cancel)
        local = plan.source(item)
        remote = base / item.name
        parent = base
        for part in PurePosixPath(item.name).parts[:-1]:
            parent /= part
            if parent not in ready:
                ensure_folder(sftp, parent)
                ready.add(parent)
        info = attributes(sftp, remote)
        if info and not stat.S_ISREG(info.st_mode):
            raise ValueError(f"远端文件类型异常 · {remote}")
        offset = info.st_size if info else 0
        if offset > item.size or (published and (not info or offset != item.size)):
            raise ValueError(f"远端大小不同，请换一个名称 · {item.name}")

        def report_read(count, name=item.name, start=done, transferred=sent):
            progress("断点校验", name, start + count, total, transferred)

        if info:
            existing = checksum(sftp, remote, offset, cancel, report_read)
            if offset == item.size:
                if existing != item.digest:
                    raise ValueError(f"远端内容不同，请换一个名称 · {item.name}")
                done += item.size
                continue

        with local.open("rb") as src:
            if stamp(os.fstat(src.fileno())) != item.identity:
                raise ValueError(f"本地文件已变化 · {item.name}")
            if offset:
                prefix = sha256()
                while src.tell() < offset:
                    check(cancel)
                    block = src.read(min(BLOCK, offset - src.tell()))
                    if not block:
                        raise ValueError(f"本地文件已截短 · {item.name}")
                    prefix.update(block)
                if prefix.hexdigest() != existing:
                    raise ValueError(f"断点前内容不同，请换一个名称 · {item.name}")
            check(cancel)
            with sftp.open(str(remote), "r+b" if info else "wxb") as dst:
                if offset:
                    dst.seek(offset)
                dst.set_pipelined(True)
                while src.tell() < item.size:
                    check(cancel)
                    block = src.read(min(BLOCK, item.size - src.tell()))
                    if not block:
                        raise ValueError(f"本地文件已截短 · {item.name}")
                    dst.write(block)
                    sent += len(block)
                    # Reserve half the remaining work for remote read-back.
                    progress("上传", item.name, done + (offset + src.tell()) // 2, total, sent)
        plan.source(item)

        def verified(count, name=item.name, start=done, transferred=sent, length=item.size, resume=offset):
            completed = (resume + length + count * (length - resume) // max(1, length)) // 2
            progress("回读校验", name, start + completed, total, transferred)

        if checksum(sftp, remote, item.size, cancel, verified) != item.digest:
            raise ValueError(f"回读校验未通过，未发布 · {item.name}")
        done += item.size
    for item in plan.items:
        check(cancel)
        plan.source(item)
    if not published:
        verify_tree(sftp, stage, plan.items, cancel, True)
        check(cancel)
        # Standard SFTP rename refuses an existing destination (unlike posix_rename).
        sftp.rename(str(stage), str(target))
    progress("完成", plan.target, total, total, sent)
    return sent
