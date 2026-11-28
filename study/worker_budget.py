"""Size question workers against the CPU, host RAM and CUDA budget of this session."""
import math
import os
from pathlib import Path


GIB = 1024 ** 3


def read_text(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ''


def cgroup_paths(controller):
    root = Path('/sys/fs/cgroup')
    found = {root, root / controller}
    for line in read_text(Path('/proc/self/cgroup')).splitlines():
        _, controllers, member = line.split(':', 2)
        if controllers and controller not in controllers.split(','):
            continue
        bases = [root] if not controllers else [root/controller, root/controllers]
        for base in bases:
            path = base / member.lstrip('/')
            if '..' in path.parts:
                continue
            while path != base:
                found.add(path)
                path = path.parent
            found.add(base)
    return found


def cpu_slots():
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    for group in cgroup_paths('cpu'):
        quota = read_text(group/'cpu.max').split()
        if not quota:
            quota = [read_text(group/'cpu.cfs_quota_us'), read_text(group/'cpu.cfs_period_us')]
        if len(quota) == 2 and all(v.isdigit() and int(v)>0 for v in quota):
            available = min(available, math.ceil(int(quota[0])/int(quota[1])))
    return max(1, available)


def available_ram():
    try:
        import psutil
        available = psutil.virtual_memory().available
    except ImportError:
        info = read_text(Path('/proc/meminfo')).splitlines()
        available = next((int(l.split()[1])*1024 for l in info if l.startswith('MemAvailable:')), 2*GIB)
    for group in cgroup_paths('memory'):
        for limit_file, usage_file in [('memory.max','memory.current'),
                                       ('memory.limit_in_bytes','memory.usage_in_bytes')]:
            limit, used = read_text(group/limit_file), read_text(group/usage_file)
            if limit.isdigit() and used.isdigit():
                available = min(available, max(0, int(limit)-int(used)))
    return available


def budget(dataset, hybrid, requested, pending):
    cpus, ram = cpu_slots(), available_ram()
    # Allow for each worker's private index, model, and RDF execution subprocess.
    per_worker = ((2 if dataset=='spider' else 1.5) if hybrid
                  else (1 if dataset=='spider' else .5))*GIB
    ram_slots = max(1, int((ram-max(GIB, .12*ram))/per_worker))
    slots = min(cpus, ram_slots, pending)
    if requested != 'auto':
        slots = min(slots, int(requested))
    devices = [None]*slots
    gpu_free = []
    if hybrid:
        import torch
        if torch.cuda.is_available():
            gpu_free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
            capacities = [max(0,int((free-max(.5*GIB,.1*free))/(1.25*GIB))) for free in gpu_free]
            # Spread one worker over each GPU before sharing a GPU between workers.
            devices = [i for lane in range(min(slots,max(capacities,default=0)))
                       for i,n in enumerate(capacities) if lane<n][:slots]
            if not devices:
                devices = [None]*slots
    return devices, dict(cpu_slots=cpus, available_ram_GiB=round(ram/GIB,1),
                         gpu_free_GiB=[round(v/GIB,1) for v in gpu_free], workers=len(devices))
