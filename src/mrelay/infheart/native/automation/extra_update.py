# SPDX-License-Identifier: GPL-3.0-only
"""Offline ZIP library. Deployment requires explicit confirmation. Never imports or enables packages."""
import ast
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from uuid import uuid4
import zipfile
import bpy

_NAMES=('MRelay','MESHmachine','MACHIN3tools')
_MAX=256*1024*1024
_RESERVED=re.compile(r'^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)',re.I)


def _check(value,message):
    if not value:
        raise ValueError(message)


def _result(kind,**data):
    return dict(passed=True,geometry_checked=False,issues=[],operation=dict(kind=kind,**data))


def _ordinary(path):
    _check(not path.is_symlink() and not getattr(path,'is_junction',lambda:False)(),
           'Links are not allowed in the offline library')
    if path.exists():
        _check(not getattr(path.stat(),'st_file_attributes',0)&0x400,'Reparse point rejected')
    return path


def _root(library):
    p=Path(library)
    _check(p.is_absolute() and p.anchor==p.drive+os.sep and not p.drive.startswith(chr(92)) and
           p.is_dir() and p!=p.parent,'Choose an absolute, local library directory')
    for level in (*p.parents,p):
        _ordinary(level)
    root=p.resolve()
    protected=[Path(__file__).resolve().parents[1]]
    protected.extend(Path(x).resolve() for x in bpy.utils.script_paths() if x)
    protected.extend(Path(x).resolve() for x in (bpy.utils.user_resource('SCRIPTS'),bpy.utils.user_resource('EXTENSIONS')) if x)
    _check(not any(root.is_relative_to(path) for path in protected),'Select a library outside live Blender paths')
    return root


def _part(s):
    _check(s and len(s)<=150 and s==s.strip() and not s.endswith('.') and
           not _RESERVED.match(s) and all(ord(c)>=32 and c not in '<>:"/|?*' and c!=chr(92) for c in s),
           'Unsafe path segment')
    return s


def _pin(pin):
    _check(isinstance(pin,str) and re.fullmatch('[a-fA-F0-9]{64}',pin),'Explicit SHA256 required')
    return pin.lower()


def _metadata(code,name):
    _check(len(code)<=1024*1024,'Oversized metadata')
    tree=ast.parse(code.decode('utf-8-sig'))
    values=[n.value for n in tree.body if isinstance(n,ast.Assign)
            and any(isinstance(v,ast.Name) and v.id=='bl_info' for v in n.targets)]
    _check(len(values)==1,'Expected one static bl_info assignment')
    meta=ast.literal_eval(values[0])
    _check(type(meta)==dict and meta.get('name')==name,'Package identity mismatch')
    version=meta.get('version')
    _check(isinstance(version,(list,tuple)) and 3<=len(version)<=5 and
           all(type(n)==int and 0<=n<100000 for n in version[:3]) and
           all(type(n) in (int,str) and len(str(n))<=32 for n in version[3:]),'Invalid version tuple')
    req=meta.get('blender')
    _check(isinstance(req,(tuple,list)) and len(req)==3 and all(type(x)==int and 0<=x<100000 for x in req),
           'Invalid minimum Blender version')
    return dict(addon=name,version=list(version),blender=list(req),compatible=tuple(req)<=bpy.app.version)


def _inspect(archive,dest=None):
    items=archive.infolist()
    _check(0<len(items)<=4096,'Invalid ZIP entry count')
    total=0
    name=None
    records={}
    seen=set()
    for info in items:
        raw=info.orig_filename
        _check(raw==info.filename and not info.flag_bits&1,'Invalid or encrypted entry')
        parts=tuple(_part(s) for s in raw.removesuffix('/').split('/'))
        _check(len(parts)<=32 and len(raw)<=400,'Path too long')
        name=name or parts[0]
        _check(name in _NAMES and parts[0]==name,'ZIP requires one approved add-on root')
        kind=stat.S_IFMT(info.external_attr>>16)
        _check(kind in (0,stat.S_IFDIR if info.is_dir() else stat.S_IFREG) and not info.external_attr&0x400,
               'Special files are not supported')
        key=raw.removesuffix('/').casefold()
        _check(key not in seen,'Duplicate ZIP member')
        seen.add(key)
        total+=info.file_size
        _check(total<=_MAX and info.compress_type in (0,8),'ZIP size or compression out of bounds')
        if not info.is_dir():
            _check(len(parts)>1,'Expected package directory')
            records[parts]=info
    init=records.get((name,'__init__.py'))
    _check(init and init.file_size<=1024*1024,'Missing package metadata')
    meta=_metadata(archive.read(init),name)
    for parts,info in records.items():
        with archive.open(info) as src:
            if dest:
                out=dest.joinpath(*parts)
                out.parent.mkdir(parents=True,exist_ok=True)
                with out.open('xb') as dst:
                    shutil.copyfileobj(src,dst,65536)
            else:
                while src.read(65536):
                    pass
    return meta


def _digest(src):
    sha=hashlib.sha256()
    while block:=src.read(65536):
        sha.update(block)
    return sha.hexdigest()


def _archive(root,filename):
    p=_ordinary(root/_part(filename))
    _check(p.suffix.lower()=='.zip' and p.is_file() and p.stat().st_size<=_MAX,'Choose a local ZIP file')
    return p


def _dir(p):
    _ordinary(p)
    p.mkdir(exist_ok=True)
    return p


@contextmanager
def _locked(root):
    store=_dir(root/'.mrelay-offline')
    lock=store/'.busy'
    with lock.open('xb'):
        pass
    try:
        _dir(store/'active')
        _dir(store/'backups')
        yield store
    finally:
        lock.unlink()


def _current(slot):
    _ordinary(slot)
    package=_ordinary(slot/'package.zip')
    _check(package.is_file() and package.stat().st_size<=_MAX,'Unknown slot layout')
    with package.open('rb') as fp:
        sha=_digest(fp)
        fp.seek(0)
        with zipfile.ZipFile(fp) as z:
            data=_inspect(z)
    _check(_ordinary(slot/data['addon']).is_dir(),'Missing extracted package')
    return dict(data,sha256=sha)


def rescan(ctx,library):
    root=_root(library)
    found=[]
    rejected=[]
    for path in sorted(root.iterdir()):
        if path.suffix.lower()!='.zip':
            continue
        try:
            with _archive(root,path.name).open('rb') as fp:
                sha=_digest(fp)
                fp.seek(0)
                with zipfile.ZipFile(fp) as z:
                    found.append(dict(_inspect(z),archive=path.name,sha256=sha))
        except Exception as err:
            rejected.append(dict(archive=path.name,reason=str(err)))
    active={}
    backups={}
    store=_ordinary(root/'.mrelay-offline')
    if store.exists():
        for bucket,output in [('active',active),('backups',backups)]:
            folder=_ordinary(store/bucket)
            if folder.is_dir():
                for slot in folder.iterdir():
                    if slot.name in _NAMES or re.fullmatch('[a-f0-9]{32}',slot.name):
                        output[slot.name]=_current(slot)
    return _result('addon_rescan',archives=found,rejected=rejected,active=active,backups=backups)


def _replace(store,path,pin,expected=None):
    with tempfile.TemporaryDirectory(dir=store) as temp:
        staged=Path(temp)/'slot'
        staged.mkdir()
        snapshot=staged/'package.zip'
        with path.open('rb') as src,snapshot.open('xb') as out:
            shutil.copyfileobj(src,out,65536)
        with snapshot.open('rb') as fp:
            digest=_digest(fp)
            _check(digest==_pin(pin),'SHA256 mismatch')
            fp.seek(0)
            with zipfile.ZipFile(fp) as z:
                data=_inspect(z,staged)
        addon=data['addon']
        _check(data['compatible'] and (expected is None or addon==expected),'Unexpected package or incompatible Blender')
        active=_ordinary(store/'active'/addon)
        old=None
        if active.exists():
            _check(_current(active)['addon']==addon,'Unknown slot')
            old=store/'backups'/uuid4().hex
            active.rename(old)
        try:
            staged.rename(active)
        except Exception:
            if old:
                old.rename(active)
            raise
        return dict(data,sha256=digest,backup=old.name if old else None,folder=str(active/addon))


def use(ctx,library,archive,sha256):
    root=_root(library)
    with _locked(root) as store:
        return _result('addon_use',**_replace(store,_archive(root,archive),sha256))


def remove(ctx,library,addon,sha256):
    _check(addon in _NAMES,'Unknown package')
    with _locked(_root(library)) as store:
        active=store/'active'/addon
        data=_current(active)
        _check(data['addon']==addon and data['sha256']==_pin(sha256),'Active package mismatch')
        backup=store/'backups'/uuid4().hex
        active.rename(backup)
        return _result('addon_remove',backup=backup.name,**data)


def rollback(ctx,library,addon,backup,sha256):
    _check(addon in _NAMES and re.fullmatch('[a-f0-9]{32}',backup),'Invalid rollback identifier')
    with _locked(_root(library)) as store:
        folder=_ordinary(store/'backups'/backup)
        return _result('addon_rollback',**_replace(store,_archive(folder,'package.zip'),sha256,addon))


TOOLS=dict(addon_rescan=rescan,addon_use=use,addon_remove=remove,addon_rollback=rollback)


def _profile(directory):
    path=Path(directory)
    _check(path.is_absolute() and path.is_dir() and path.name.lower()=='addons'
           and path.parent.name.lower()=='scripts' and not path.drive.startswith(chr(92)),
           'Select an existing local Blender scripts/addons directory')
    for level in (*path.parents,path):
        _ordinary(level)
    return path


def _swap_dir(folder,addon,source):
    # Only rename previously installed folders after identifying their static metadata.
    live=_ordinary(folder/addon)
    previous=None
    if live.exists():
        init=_ordinary(live/'__init__.py')
        _check(init.is_file() and init.stat().st_size<=1024*1024,'Unrecognized installed directory')
        _metadata(init.read_bytes(),addon)
        previous=_dir(folder.parent/'.mrelay-versions')/uuid4().hex
        previous.mkdir()
        live.rename(previous/addon)
    try:
        source.rename(live)
    except Exception:
        if previous:
            (previous/addon).rename(live)
        raise
    return dict(folder=str(live),backup=previous.name if previous else None,restart_required=True)


def deploy(ctx,library,addon,sha256,directory,confirm=False):
    """Explicitly install a trusted staged ZIP to a chosen Blender scripts/addons folder on disk."""
    _check(confirm is True and addon in _NAMES,'Explicit installation confirmation required')
    folder=_profile(directory)
    root=_root(library)
    _check(not root.is_relative_to(folder),'Keep the library outside the destination')
    with _locked(root) as store:
        slot=_ordinary(store/'active'/addon)
        package=_archive(slot,'package.zip')
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            temp=Path(tmp)
            with package.open('rb') as fp:
                _check(_digest(fp)==_pin(sha256),'Unexpected staged version')
                fp.seek(0)
                with zipfile.ZipFile(fp) as archive:
                    data=_inspect(archive,temp)
            _check(data['addon']==addon and data['compatible'],'Incorrect or incompatible package')
            return _result('addon_deploy',**data,**_swap_dir(folder,addon,temp/addon))


def revert(ctx,directory,addon,backup,confirm=False):
    """Swap a previous deployment back, retaining the replaced version."""
    _check(confirm is True and addon in _NAMES and re.fullmatch('[0-9a-f]{32}',backup),'Invalid backup')
    folder=_profile(directory)
    store=_ordinary(folder.parent/'.mrelay-versions')
    src=_ordinary(_ordinary(store/backup)/addon)
    code=_ordinary(src/'__init__.py')
    _check(code.is_file() and code.stat().st_size<=1024*1024,'Missing previous package')
    data=_metadata(code.read_bytes(),addon)
    return _result('addon_revert',**data,**_swap_dir(folder,addon,src))


TOOLS.update(addon_deploy=deploy,addon_revert=revert)
