# vm_sim.py
# Simple VM & Process Management Simulator
# Save this file as vm_sim.py inside project-vm/code

from dataclasses import dataclass, field
from typing import List, Optional, Dict
import heapq
import time
import pandas as pd
import os
import json

@dataclass
class Process:
    pid: int
    name: str
    arrival: int
    burst: int
    priority: int = 0
    mem: int = 0
    remaining: int = field(init=False)
    start_time: Optional[int] = None
    finish_time: Optional[int] = None
    state: str = field(default="new")  # new, ready, running, waiting, terminated
    allocated_addr: Optional[int] = None

    def __post_init__(self):
        self.remaining = self.burst

class MemoryManager:
    def __init__(self, total_mem:int = 1024):
        self.total = total_mem
        # free_list of (start, size), always sorted by start
        self.free_list = [(0, total_mem)]
        self.allocations = {}  # pid -> (start, size)

    def allocate(self, pid:int, size:int) -> Optional[int]:
        for i, (start, sz) in enumerate(self.free_list):
            if sz >= size:
                addr = start
                # shrink or pop
                if sz == size:
                    self.free_list.pop(i)
                else:
                    self.free_list[i] = (start + size, sz - size)
                self.allocations[pid] = (addr, size)
                return addr
        return None

    def free(self, pid:int):
        if pid not in self.allocations:
            return
        start, size = self.allocations.pop(pid)
        # insert and merge
        self.free_list.append((start, size))
        self.free_list.sort()
        merged = []
        for st, sz in self.free_list:
            if not merged:
                merged.append((st, sz))
            else:
                last_st, last_sz = merged[-1]
                if last_st + last_sz == st:
                    merged[-1] = (last_st, last_sz + sz)
                else:
                    merged.append((st, sz))
        self.free_list = merged

    def status(self):
        return {"free_blocks": list(self.free_list), "allocations": dict(self.allocations)}

class VM_Simulator:
    def __init__(self, total_memory=1024):
        self.time = 0
        self.processes: Dict[int, Process] = {}
        self.memory = MemoryManager(total_memory)
        self.pid_counter = 1
        self.ready_queue: List[int] = []
        self.timeline: List[Optional[int]] = []  # pid or None for idle
        self.log = []

    def create_process(self, name:str, arrival:int, burst:int, mem:int, priority:int=0):
        pid = self.pid_counter
        p = Process(pid=pid, name=name, arrival=arrival, burst=burst, priority=priority, mem=mem)
        self.processes[pid] = p
        self.pid_counter += 1
        return pid

    def admit_new_arrivals(self):
        for pid, p in list(self.processes.items()):
            if p.arrival <= self.time and p.state == "new":
                # try allocate memory
                addr = self.memory.allocate(pid, p.mem)
                if addr is not None:
                    p.allocated_addr = addr
                    p.state = "ready"
                    self.ready_queue.append(pid)
                    self.log.append(f"t={self.time}: Process {p.name}(PID={pid}) arrived and allocated mem at {addr}.")
                else:
                    # cannot allocate now; remain new and will try later
                    self.log.append(f"t={self.time}: Process {p.name}(PID={pid}) arrived but memory insufficient. Waiting.")

    def run_round_robin(self, time_quantum=2, max_time=200):
        # Reset sim state
        self.time = 0
        self.timeline.clear()
        self.log.clear()
        # Reset statuses of processes that are new (but keep the ones already terminated untouched)
        for p in self.processes.values():
            if p.state == "new":
                p.remaining = p.burst
                p.start_time = None
                p.finish_time = None

        while self.time < max_time:
            # admit arriving processes
            self.admit_new_arrivals()

            # If ready_queue empty, idle
            if not self.ready_queue:
                # check if all processes terminated
                if all(p.state == "terminated" for p in self.processes.values()):
                    break
                # idle for one time unit
                self.timeline.append(None)
                self.log.append(f"t={self.time}: CPU idle.")
                self.time += 1
                continue

            pid = self.ready_queue.pop(0)
            p = self.processes[pid]
            if p.state in ("ready", "running"):
                p.state = "running"
                if p.start_time is None:
                    p.start_time = self.time
                burst = min(time_quantum, p.remaining)
                for bt in range(burst):
                    self.timeline.append(pid)
                    self.time += 1
                    p.remaining -= 1
                    # admit new arrivals during execution (they will be allocated and appended)
                    self.admit_new_arrivals()
                # time slice finished or process finished
                if p.remaining == 0:
                    p.finish_time = self.time
                    p.state = "terminated"
                    # free memory
                    self.memory.free(pid)
                    self.log.append(f"t={self.time}: Process {p.name}(PID={pid}) finished. Memory freed.")
                else:
                    p.state = "ready"
                    self.ready_queue.append(pid)  # requeue
                    self.log.append(f"t={self.time}: Time quantum over for PID={pid}. Remaining={p.remaining}")
            else:
                # if not ready or running (e.g., waiting), skip
                pass

        # compute metrics
        metrics = []
        for pid, p in sorted(self.processes.items()):
            tat = (p.finish_time - p.arrival) if p.finish_time is not None else None
            wt = (tat - p.burst) if tat is not None else None
            metrics.append({"PID": pid, "Name": p.name, "Arrival": p.arrival, "Burst": p.burst,
                            "Mem": p.mem, "Start": p.start_time, "Finish": p.finish_time,
                            "Turnaround": tat, "Waiting": wt})
        metrics_df = pd.DataFrame(metrics)
        return metrics_df

    def run_priority_nonpreemptive(self, max_time=200):
        # Simpler: pick ready process with highest priority (lowest number) when CPU idle
        self.time = 0
        self.timeline.clear()
        self.log.clear()
        for p in self.processes.values():
            p.remaining = p.burst
            p.start_time = None
            p.finish_time = None
            if p.state != "terminated":
                p.state = "new"
                p.allocated_addr = None
        ready_heap = []  # (priority, arrival_time, pid)
        while self.time < max_time:
            self.admit_new_arrivals()
            # populate heap from ready_queue
            for pid in list(self.ready_queue):
                p = self.processes[pid]
                if p.state == "ready":
                    heapq.heappush(ready_heap, (p.priority, p.arrival, pid))
                    self.ready_queue.remove(pid)
            if not ready_heap:
                if all(p.state == "terminated" for p in self.processes.values()):
                    break
                self.timeline.append(None)
                self.log.append(f"t={self.time}: CPU idle.")
                self.time += 1
                continue
            _, _, pid = heapq.heappop(ready_heap)
            p = self.processes[pid]
            p.state = "running"
            if p.start_time is None:
                p.start_time = self.time
            # run to completion
            for _ in range(p.remaining):
                self.timeline.append(pid)
                self.time += 1
                p.remaining -= 1
                self.admit_new_arrivals()
            p.finish_time = self.time
            p.state = "terminated"
            self.memory.free(pid)
            self.log.append(f"t={self.time}: PID={pid} completed under priority scheduling.")

        # metrics
        metrics = []
        for pid, p in sorted(self.processes.items()):
            tat = (p.finish_time - p.arrival) if p.finish_time is not None else None
            wt = (tat - p.burst) if tat is not None else None
            metrics.append({"PID": pid, "Name": p.name, "Arrival": p.arrival, "Burst": p.burst,
                            "Mem": p.mem, "Start": p.start_time, "Finish": p.finish_time,
                            "Turnaround": tat, "Waiting": wt})
        metrics_df = pd.DataFrame(metrics)
        return metrics_df

def save_output(out, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "demo_output.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path

def demo_run_and_save(out_dir="./outputs"):
    # Create a demo VM and processes
    vm = VM_Simulator(total_memory=512)  # smaller memory to show allocation failures

    # Sample processes (name, arrival, burst, mem, priority)
    vm.create_process("P1", arrival=0, burst=5, mem=100, priority=1)
    vm.create_process("P2", arrival=1, burst=3, mem=200, priority=2)
    vm.create_process("P3", arrival=2, burst=8, mem=150, priority=1)
    vm.create_process("P4", arrival=3, burst=4, mem=120, priority=3)
    vm.create_process("P5", arrival=4, burst=6, mem=90, priority=2)

    print("=== Running Round Robin (quantum=2) Demo ===\n")
    rr_metrics = vm.run_round_robin(time_quantum=2, max_time=200)
    print(rr_metrics.to_string(index=False))
    print("\nMemory status after RR run:", vm.memory.status())
    print("\nLog (last 15 lines):")
    for line in vm.log[-15:]:
        print(line)

    # For the priority demo, recreate the simulator and the processes to reset memory and states
    vm2 = VM_Simulator(total_memory=512)
    vm2.create_process("P1", arrival=0, burst=5, mem=100, priority=1)
    vm2.create_process("P2", arrival=1, burst=3, mem=200, priority=2)
    vm2.create_process("P3", arrival=2, burst=8, mem=150, priority=1)
    vm2.create_process("P4", arrival=3, burst=4, mem=120, priority=3)
    vm2.create_process("P5", arrival=4, burst=6, mem=90, priority=2)

    print("\n=== Running Priority (non-preemptive) Demo ===\n")
    pr_metrics = vm2.run_priority_nonpreemptive(max_time=200)
    print(pr_metrics.to_string(index=False))
    print("\nMemory status after Priority run:", vm2.memory.status())
    print("\nLog (last 15 lines):")
    for line in vm2.log[-15:]:
        print(line)

    # Save demo output to files for inclusion in report/video
    out = {
        "rr_metrics": rr_metrics.to_dict(orient="records"),
        "priority_metrics": pr_metrics.to_dict(orient="records"),
        "rr_log": vm.log,
        "priority_log": vm2.log,
        "rr_memory": vm.memory.status(),
        "priority_memory": vm2.memory.status()
    }
    saved_path = save_output(out, out_dir)
    print(f"\nSaved demo_output.json to {saved_path}")

if __name__ == "__main__":
    demo_run_and_save(out_dir=os.path.join(os.getcwd(), "..", "outputs") if os.getcwd().endswith("code") else "./outputs")
