# EkkoFlex prototype (FreePastry, real sockets)

Small-scale validation of queue-aware routing and placement for the TPDS revision.
Source: `src/EkkoFlexProto.java` (package `rice.pastry.testing.ekko`), built against FreePastry 2.1 (`lib/pastry.jar`, BSD-style license in `lib/LICENSE-FreePastry.txt`).

## What runs
* Every node is a FreePastry 2.1 node (`SocketPastryNodeFactory`, TCP/UDP on its own port), `pastry_rtMax = 3`.
* Each node has one FIFO worker that serializes forwarding work (exp., mean 0.5 ms) and function execution
  (lognormal, mean 8 ms; +40 ms cold start on an image-cache miss; LRU cache of 8 images). Execution is emulated by
  waiting until the computed completion time (no CPU burn), so the queue model is exact.
* Requests travel hop by hop with `routeMsgDirect`; one-way link latency is injected at the application layer
  (5 ms within a zone, 50 ms across zones; set `--intraMs 0 --interMs 0` on a geo-distributed testbed).
* Queue state: a 16-byte record <backlog, service rate, timestamp> is piggybacked on every request and per-hop
  acknowledgment; links idle for T_ref get a standalone state message; records older than 5 T_ref are treated as
  unavailable (mean of the other candidates). Image-cache state of neighbors is inferred from the node's own dispatch history.
* Routing: progress candidates = routing-table slot entries for the next digit + leaf-set members with a longer prefix;
  only in-zone candidates are eligible; if none, the boundary rule walks inside the zone to the node closest to the key,
  then leaves the zone with one deterministic hop. Final delivery via the leaf set is deterministic.
* Placement at the root: root + up to 7 in-zone leaf-set neighbors.
* Policies differ only in the selection step: EKKO (root execution, deterministic progress), GREEDY (argmin Eq. 2),
  PO2 (shorter observed queue of two sampled candidates), EKKOFLEX (Algorithm 2: EXP3 mixed with softmax,
  kappa=0.7, tau=20 ms, gamma 0.02 -> 0.005 (rho=0.97), eta=0.1, W=25).

## Workload
64 functions, Zipf(1.2) popularity, 8 keys per function; Poisson arrivals at a random ingress node.

## Running locally
    ./build.sh    # JDK 17+
    scripts/run_local.sh 4 16 400 60 PO2:100,GREEDY:100,PO2:100,EKKOFLEX:100,EKKO:100 out 1 4
    python3 scripts/analyze.py out --skipFirst --warm 15
(4 zones x 16 nodes, 400 req/s per zone, 60 s per phase, 4 JVMs per zone; phase list = POLICY:T_REF_MS.)

## Running on EC2
    scripts/ec2/run_ec2.sh hosts.txt <nodesPerHost> <ratePerHost> 60 <phases> <runName> <seed>
    scripts/ec2/collect_ec2.sh hosts.txt <runName>
`hosts.txt`: `private_ip zone` per line (see `hosts.example`).

## Emulation notes (things that had to be fixed for a faithful local run)
* FreePastry defaults (writer queue 30 messages, 300 open sockets per JVM) drop/stall messages when a JVM hosts many
  nodes; raised in code.
* One FreePastry selector thread per JVM; 4 nodes per JVM keeps the transport from becoming the bottleneck
  (verify: `transit_p95` in the analysis should stay near the injected link latency).
* Booting from a list of bootstraps makes joins slow; each attempt uses one bootstrap, a failed node is replaced,
  and the launcher restarts a JVM that fails to join.
* Work queued in a previous phase is discarded at a phase change; phase 0 is a warm-up and is excluded.
