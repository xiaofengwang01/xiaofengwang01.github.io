---
layout: blog_post
title: "Communication Topology: Reading an 8x H20 Server's Interconnects from nvidia-smi topo -m"
date: 2026-12-08
tags: [GPU, Topology, PCIe, RDMA, Systems]
description: "A visual walkthrough of an 8x NVIDIA H20 server's hardware topology from nvidia-smi topo -m, covering NVLink, PCIe switches and bridges, NUMA domains, and GPU-NIC affinity."
---

When running multi-node distributed training or inference, understanding the cluster network is only half the story. The first step is almost always to inspect the **intra-node hardware topology**—how GPUs connect to one another, which NIC sits closest to each GPU, and whether traffic leaving the node has to detour through the CPU or cross NUMA boundaries. All of these directly determine multi-node communication bandwidth and latency.

## `nvidia-smi topo -m`

On an 8x NVIDIA H20 server, running `nvidia-smi topo -m` produces the following topology matrix:

```text
        GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7    NIC0    NIC1    NIC2    NIC3    NIC4    NIC5    NIC6    NIC7    NIC8    NIC9    CPU Affinity    NUMA Affinity  GPU NUMA ID
GPU0     X      NV18    NV18    NV18    NV18    NV18    NV18    NV18    SYS     SYS     PXB     NODE    SYS     SYS     SYS     SYS     SYS     SYS     0-31,128-159    0              N/A
GPU1    NV18     X      NV18    NV18    NV18    NV18    NV18    NV18    SYS     SYS     NODE    PXB     SYS     SYS     SYS     SYS     SYS     SYS     0-31,128-159    0              N/A
GPU2    NV18    NV18     X      NV18    NV18    NV18    NV18    NV18    SYS     SYS     SYS     SYS     PXB     NODE    SYS     SYS     SYS     SYS     32-63,160-191   1              N/A
GPU3    NV18    NV18    NV18     X      NV18    NV18    NV18    NV18    SYS     SYS     SYS     SYS     NODE    PXB     SYS     SYS     SYS     SYS     32-63,160-191   1              N/A
GPU4    NV18    NV18    NV18    NV18     X      NV18    NV18    NV18    NODE    NODE    SYS     SYS     SYS     SYS     PXB     NODE    SYS     SYS     64-95,192-223   2              N/A
GPU5    NV18    NV18    NV18    NV18    NV18     X      NV18    NV18    NODE    NODE    SYS     SYS     SYS     SYS     NODE    PXB     SYS     SYS     64-95,192-223   2              N/A
GPU6    NV18    NV18    NV18    NV18    NV18    NV18     X      NV18    SYS     SYS     SYS     SYS     SYS     SYS     SYS     SYS     PXB     NODE    96-127,224-255  3              N/A
GPU7    NV18    NV18    NV18    NV18    NV18    NV18    NV18     X      SYS     SYS     SYS     SYS     SYS     SYS     SYS     SYS     NODE    PXB     96-127,224-255  3              N/A
NIC0    SYS     SYS     SYS     SYS     NODE    NODE    SYS     SYS      X      PIX     SYS     SYS     SYS     SYS     NODE    NODE    SYS     SYS
NIC1    SYS     SYS     SYS     SYS     NODE    NODE    SYS     SYS     PIX      X      SYS     SYS     SYS     SYS     NODE    NODE    SYS     SYS
NIC2    PXB     NODE    SYS     SYS     SYS     SYS     SYS     SYS     SYS     SYS      X      NODE    SYS     SYS     SYS     SYS     SYS     SYS
NIC3    NODE    PXB     SYS     SYS     SYS     SYS     SYS     SYS     SYS     SYS     NODE     X      SYS     SYS     SYS     SYS     SYS     SYS
NIC4    SYS     SYS     PXB     NODE    SYS     SYS     SYS     SYS     SYS     SYS     SYS     SYS      X      NODE    SYS     SYS     SYS     SYS
NIC5    SYS     SYS     NODE    PXB     SYS     SYS     SYS     SYS     SYS     SYS     SYS     SYS     NODE     X      SYS     SYS     SYS     SYS
NIC6    SYS     SYS     SYS     SYS     PXB     NODE    SYS     SYS     NODE    NODE    SYS     SYS     SYS     SYS      X      NODE    SYS     SYS
NIC7    SYS     SYS     SYS     SYS     NODE    PXB     SYS     SYS     NODE    NODE    SYS     SYS     SYS     SYS     NODE     X      SYS     SYS
NIC8    SYS     SYS     SYS     SYS     SYS     SYS     PXB     NODE    SYS     SYS     SYS     SYS     SYS     SYS     SYS     SYS      X      NODE
NIC9    SYS     SYS     SYS     SYS     SYS     SYS     NODE    PXB     SYS     SYS     SYS     SYS     SYS     SYS     SYS     SYS     NODE     X

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks

NIC Legend:

  NIC0: mlx5_16
  NIC1: mlx5_17
  NIC2: mlx5_bond_1
  NIC3: mlx5_bond_2
  NIC4: mlx5_bond_3
  NIC5: mlx5_bond_4
  NIC6: mlx5_bond_5
  NIC7: mlx5_bond_6
  NIC8: mlx5_bond_7
  NIC9: mlx5_bond_8
```

## GPU-to-GPU Interconnect: 8-GPU NVLink Full Mesh

Looking strictly at the top-left 8×8 submatrix of GPUs, every pair of GPUs is connected via `NV18`—meaning all 8 GPUs form a **full-mesh topology** through **NVSwitch** with 18 bonded NVLink lanes per GPU. Intra-node GPU-to-GPU communication runs directly over NVLink and bypasses PCIe completely:

| | GPU0 | GPU1 | GPU2 | GPU3 | GPU4 | GPU5 | GPU6 | GPU7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPU0** | X | NV18 | NV18 | NV18 | NV18 | NV18 | NV18 | NV18 |
| **GPU1** | NV18 | X | NV18 | NV18 | NV18 | NV18 | NV18 | NV18 |
| **GPU2** | NV18 | NV18 | X | NV18 | NV18 | NV18 | NV18 | NV18 |
| **GPU3** | NV18 | NV18 | NV18 | X | NV18 | NV18 | NV18 | NV18 |
| **GPU4** | NV18 | NV18 | NV18 | NV18 | X | NV18 | NV18 | NV18 |
| **GPU5** | NV18 | NV18 | NV18 | NV18 | NV18 | X | NV18 | NV18 |
| **GPU6** | NV18 | NV18 | NV18 | NV18 | NV18 | NV18 | X | NV18 |
| **GPU7** | NV18 | NV18 | NV18 | NV18 | NV18 | NV18 | NV18 | X |

## Visualizing the Server Topology

Translating the raw matrix into a hardware diagram gives an immediate bird's-eye view of the node. Omitting the non-compute `NIC0 / NIC1` ports, the 8 GPUs and 8 compute RDMA NICs (`mlx5_bond_1` – `mlx5_bond_8`) form a clean, symmetric **4 NUMA × 2 GPU-NIC rail** layout:

![8x H20 Server Compute Topology](/assets/images/blog/h20-server-compute-topology.jpg)

## NICs and the PCIe Tree Topology

**NIC** stands for Network Interface Controller. This 8x H20 node exposes 10 NVIDIA Mellanox (`mlx5` driver) RDMA devices (`NIC0` – `NIC9`):

- **`NIC2` – `NIC9` (`mlx5_bond_1` – `mlx5_bond_8`)**: 8 link-aggregated (bonded) **compute RDMA interfaces** dedicated to multi-node GPU collective communication (typically formed by bonding 16 physical ports `mlx5_0` – `mlx5_15` in pairs), corresponding to the 8 teal NICs in the diagram above.
- **`NIC0` – `NIC1` (`mlx5_16`, `mlx5_17`)**: Two ports on a separate dual-port NIC (`PIX` to each other), attached to NUMA 2 without sharing a PCIe Switch with any GPU. These are typically used for **frontend service traffic or high-performance storage** (omitted from the compute-topology diagram above).

Here, `mlx5` is the unified Linux kernel driver prefix (`mlx5_core` / `mlx5_ib`) for Mellanox (now NVIDIA) adapters.

With the diagram above in mind, walking through the server's **PCIe tree hierarchy** makes all the labels in the diagram and matrix immediately intuitive.

### Key Concepts in the PCIe Tree: Bridge, Switch, and Host Bridge

People often say informally that "each GPU is directly connected to one NIC," but physically PCIe is **not** a point-to-point cable between two cards—it is a **tree rooted at the CPU**:

```text
                       [ SMP Interconnect (QPI / UPI / xGMI) ]
                             /                     \
               [ NUMA 0: CPU + Local RAM ]   [ NUMA 1: CPU + Local RAM ]
                     /          \
       [ PCIe Host Bridge ]  [ PCIe Host Bridge ]    <-- Root Complex inside CPU
                 |
          [ PCIe Switch ]                            <-- Switch IC (multiple PCIe Bridges)
            /         \
    (Downstream)   (Downstream)                      <-- Downstream PCIe Bridges
        /                 \
     GPU0            NIC2 (mlx5_bond_1)              <-- Leaf nodes (PCIe Endpoints)
```

From bottom to top, this tree consists of four core layers:

1. **PCIe Endpoint**
   - The leaf devices plugged into the motherboard—GPUs, NICs, NVMe SSDs, etc. Endpoints cannot wire directly to one another; they communicate through upstream bridges or switches.

2. **PCIe Bridge and PCIe Switch (`PIX` / `PXB`)**
   - A **PCIe Bridge** acts as a routing junction forwarding packets between upstream and downstream PCIe buses.
   - Because a CPU only exposes a finite number of PCIe lanes, 8-GPU servers rely on dedicated **PCIe Switches** (such as Broadcom PEX chips) to fan out lanes—much like a network switch. Logically, a PCIe Switch consists of **one upstream bridge and multiple downstream bridges** (traversing at most one bridge reports `PIX`; traversing multiple bridges without hitting the Host Bridge reports `PXB`).
   - **Why it matters**: When `GPU0` and `NIC2` sit under the same PCIe Switch, data between them can be forwarded internally via **PCIe Peer-to-Peer (GPUDirect RDMA)**, **completely bypassing the CPU and host memory**. That is what "1:1 GPU-NIC direct affinity" really means in practice.

3. **PCIe Host Bridge / Root Complex (`PHB` / `NODE`)**
   - Located inside the CPU, the Host Bridge is the main gateway between the **CPU/memory domain** and the **PCIe I/O domain**. Once traffic between two devices has to cross a Host Bridge, it has already detoured to the CPU side.
   - Modern server CPUs typically contain multiple PCIe Host Bridges per NUMA node, linked by an intra-NUMA interconnect (sharing a single Host Bridge reports `PHB`; crossing between Host Bridges within the same NUMA node reports `NODE`).

4. **NUMA Nodes and SMP Interconnect (`SYS`: QPI / UPI / xGMI)**
   - This server is divided into 4 NUMA nodes (NUMA 0 – 3), each with 64 logical CPU cores and local memory.
   - Communication across different NUMA nodes must traverse the inter-socket/inter-NUMA SMP fabric (Intel QPI/UPI or AMD xGMI/Infinity Fabric), incurring higher latency and competing for cross-NUMA bandwidth (`SYS`).

> Communication locality from closest to farthest: `NV18` (intra-node NVLink) >> `PIX` / `PXB` (direct within PCIe Switch, bypassing CPU) > `PHB` / `NODE` (intra-NUMA via CPU Host Bridges) > `SYS` (cross-NUMA).
