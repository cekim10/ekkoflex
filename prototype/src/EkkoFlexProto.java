package rice.pastry.testing.ekko;

import rice.environment.Environment;
import rice.pastry.Id;
import rice.pastry.NodeHandle;
import rice.pastry.PastryNode;
import rice.pastry.client.PastryAppl;
import rice.pastry.leafset.LeafSet;
import rice.pastry.messaging.Message;
import rice.pastry.routing.RouteSet;
import rice.pastry.routing.RoutingTable;
import rice.pastry.socket.SocketNodeHandle;
import rice.pastry.socket.SocketPastryNodeFactory;
import rice.pastry.standard.RandomNodeIdFactory;

import java.io.*;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.security.MessageDigest;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.LockSupport;

/**
 * EkkoFlex prototype on real sockets (TPDS revision, small-scale validation).
 *
 * One JVM hosts the nodes of one zone (or a subset of them). Every node is a FreePastry node with
 * its own TCP/UDP endpoint, a single FIFO execution thread (forwarding + function execution), and an
 * LRU image cache. Requests are routed hop by hop with routeMsgDirect; every request and every
 * per-hop acknowledgment carries the sender's 32-byte queue-state record, and neighbors that have been
 * idle for T_ref receive a standalone state message (Section IV-C of the revision).
 *
 * Policies (same candidate sets, differ only in selection):
 *   EKKO     : identifier progress only, execution on the root of the key (Ekko, IPDPS'25)
 *   GREEDY   : argmin of the routing cost (Eq. 2) for routing and placement
 *   PO2      : shorter observed queue of two sampled candidates
 *   EKKOFLEX : Algorithm 2 (EXP3 weights mixed with a softmax over current costs)
 *
 * Zone of a node: from --zoneMap (ip -> zone) if given, otherwise (port - basePort) / 1000.
 * Link latency (one-way, injected at the application layer): --intraMs within a zone, --interMs across.
 *
 * Run: see scripts/run_local.sh
 */
public class EkkoFlexProto {

  // ------------------------------------------------------------------ configuration
  static int BASE_PORT = 20000;
  static double INTRA_MS = 5.0, INTER_MS = 50.0;
  static double SVC_MEAN_MS = 8.0, SVC_SIGMA = 0.6, FWD_MEAN_MS = 0.5, COLD_MS = 40.0;
  static int CACHE_SIZE = 8, NB_SIZE = 7, FUNCS = 64, KEYS_PER_FUNC = 8;
  static double ZIPF = 1.2;
  static double LAM_C = 1.0, LAM_S = 1.0, LAM_P = 1.0, PROGRESS_SCALE_MS = 10.0;
  static double KAPPA = 0.7, TAU_MS = 20.0, GAMMA0 = 0.02, GAMMA_MIN = 0.005, RHO = 0.97, ETA = 0.1;
  static int EPISODE_W = 25;
  static double COST_NORM_MS = 200.0;
  static final int B = 4;
  static Map<String, Integer> ZONE_MAP = null;

  enum Policy { EKKO, GREEDY, PO2, EKKOFLEX }

  static int zoneOf(NodeHandle h) {
    if (h instanceof SocketNodeHandle) {
      InetSocketAddress a = ((SocketNodeHandle) h).getInetSocketAddress();
      if (ZONE_MAP != null) {
        Integer z = ZONE_MAP.get(a.getAddress().getHostAddress());
        if (z != null) return z;
      }
      return Math.max(0, (a.getPort() - BASE_PORT) / 1000);
    }
    return 0;
  }

  static double linkMs(int za, int zb) { return za == zb ? INTRA_MS : INTER_MS; }

  static int pfx(Id a, Id k) {
    int d = a.indexOfMSDD(k, B);
    int nd = Id.numDigits(B);
    return d < 0 ? nd : nd - 1 - d;
  }

  static int digitAt(Id k, int row) { return k.getDigit(Id.numDigits(B) - 1 - row, B); }

  // ------------------------------------------------------------------ state record
  /** 16-byte queue-state record <q_v, mu_v, tau_v>: backlog (4), service-rate estimate (4), timestamp (8). */
  public static class StateRec implements Serializable {
    public final float backlogMs;
    public final float muPerMs;
    public final long ts;
    public StateRec(float backlogMs, float muPerMs, long ts) {
      this.backlogMs = backlogMs; this.muPerMs = muPerMs; this.ts = ts;
    }
    static final int BYTES = 16;
  }
  static long TREF_MS = 100;

  static class Known {
    volatile StateRec rec;
    volatile long recvAtMs;
  }

  // ------------------------------------------------------------------ messages
  public static class Req extends Message {
    public final long reqId; public final Id key; public final int func;
    public final NodeHandle ingress; public final long t0Ms; public final int hops; public final int cross;
    public final double fwdQueueMs; public final int phase; public final StateRec st; public final NodeHandle from; public final long tok;
    public Req(int addr, long reqId, Id key, int func, NodeHandle ingress, long t0Ms, int hops, int cross,
               double fwdQueueMs, int phase, StateRec st, NodeHandle from, long tok) {
      super(addr); this.reqId = reqId; this.key = key; this.func = func; this.ingress = ingress; this.t0Ms = t0Ms;
      this.hops = hops; this.cross = cross; this.fwdQueueMs = fwdQueueMs; this.phase = phase; this.st = st; this.from = from; this.tok = tok;
    }
    public int getPriority() { return Message.LOW_PRIORITY; }
  }

  public static class Exec extends Message {
    public final Req r; public final NodeHandle root; public final StateRec st; public final NodeHandle from; public final long tok;
    public Exec(int addr, Req r, NodeHandle root, StateRec st, NodeHandle from, long tok) {
      super(addr); this.r = r; this.root = root; this.st = st; this.from = from; this.tok = tok;
    }
    public int getPriority() { return Message.LOW_PRIORITY; }
  }

  public static class Done extends Message {
    public final long reqId; public final long t0Ms; public final int hops; public final int cross;
    public final double fwdQueueMs, execQueueMs, svcMs; public final boolean cold, atRoot; public final int phase;
    public Done(int addr, long reqId, long t0Ms, int hops, int cross, double fwdQueueMs, double execQueueMs,
                double svcMs, boolean cold, boolean atRoot, int phase) {
      super(addr); this.reqId = reqId; this.t0Ms = t0Ms; this.hops = hops; this.cross = cross; this.fwdQueueMs = fwdQueueMs;
      this.execQueueMs = execQueueMs; this.svcMs = svcMs; this.cold = cold; this.atRoot = atRoot; this.phase = phase;
    }
    public int getPriority() { return Message.LOW_PRIORITY; }
  }

  /** Per-hop acknowledgment carrying the receiver's state; also closes the EXP3 decision. */
  public static class HopAck extends Message {
    public final long token; public final StateRec st; public final NodeHandle from;
    public HopAck(int addr, long token, StateRec st, NodeHandle from) { super(addr); this.token = token; this.st = st; this.from = from; }
    public int getPriority() { return Message.LOW_PRIORITY; }
  }

  public static class StateMsg extends Message {
    public final StateRec st; public final NodeHandle from;
    public StateMsg(int addr, StateRec st, NodeHandle from) { super(addr); this.st = st; this.from = from; }
    public int getPriority() { return Message.LOW_PRIORITY; }
  }

  // ------------------------------------------------------------------ Algorithm 2
  static class Exp3Selector {
    final Map<Id, Double> w = new HashMap<Id, Double>();
    final Map<Id, double[]> acc = new HashMap<Id, double[]>();
    double gamma = GAMMA0;
    int nObs = 0;

    synchronized int pick(List<NodeHandle> c, double[] cost, Random rnd, double[] probOut) {
      int n = c.size();
      double sw = 0;
      double[] wv = new double[n];
      for (int i = 0; i < n; i++) { Double x = w.get(c.get(i).getNodeId()); wv[i] = x == null ? 1.0 : x; sw += wv[i]; }
      double mn = Double.MAX_VALUE;
      for (double x : cost) mn = Math.min(mn, x);
      double se = 0;
      double[] ev = new double[n];
      for (int i = 0; i < n; i++) { ev[i] = Math.exp(-(cost[i] - mn) / TAU_MS); se += ev[i]; }
      double[] p = new double[n];
      for (int i = 0; i < n; i++) {
        double pew = (1 - gamma) * wv[i] / sw + gamma / n;
        p[i] = (1 - KAPPA) * pew + KAPPA * ev[i] / se;
      }
      double u = rnd.nextDouble(), cum = 0;
      int k = n - 1;
      for (int i = 0; i < n; i++) { cum += p[i]; if (u <= cum) { k = i; break; } }
      probOut[0] = p[k];
      return k;
    }

    synchronized void observe(Id v, double costMs, double prob) {
      double c = Math.min(1.0, Math.max(0.0, costMs / COST_NORM_MS));
      double[] a = acc.get(v);
      if (a == null) { a = new double[1]; acc.put(v, a); }
      a[0] += c / Math.max(prob, 1e-3);
      if (++nObs >= EPISODE_W) {
        for (Map.Entry<Id, double[]> e : acc.entrySet()) {
          double lhat = e.getValue()[0] / EPISODE_W;
          Double x = w.get(e.getKey());
          w.put(e.getKey(), (x == null ? 1.0 : x) * Math.exp(-ETA * lhat));
        }
        double mx = 0;
        for (double x : w.values()) mx = Math.max(mx, x);
        if (mx > 0) for (Map.Entry<Id, Double> e : w.entrySet()) e.setValue(Math.max(1e-6, e.getValue() / mx));
        acc.clear();
        nObs = 0;
        gamma = Math.max(GAMMA_MIN, gamma * RHO);
      }
    }

    synchronized void reset() { w.clear(); acc.clear(); gamma = GAMMA0; nObs = 0; }
  }

  static class Pending { final Exp3Selector sel; final Id cand; final double prob; final double linkMs;
    Pending(Exp3Selector s, Id c, double p, double l) { sel = s; cand = c; prob = p; linkMs = l; } }

  /** FreePastry 2.1 casts deserialized application messages to RawMessage; wrap Java-serialized ones. */
  static class WrapDeser extends rice.pastry.messaging.JavaSerializedDeserializer {
    WrapDeser(PastryNode pn) { super(pn); }
    public rice.p2p.commonapi.Message deserialize(rice.p2p.commonapi.rawserialization.InputBuffer buf, short type, int priority,
                                                  rice.p2p.commonapi.NodeHandle sender) throws IOException {
      return new rice.pastry.messaging.PJavaSerializedMessage((Message) super.deserialize(buf, type, priority, sender));
    }
  }

  // ------------------------------------------------------------------ node application
  static final ScheduledExecutorService DELAY = Executors.newScheduledThreadPool(4);
  static final AtomicLong TOKEN = new AtomicLong(1);

  public static class NodeApp extends PastryAppl {
    final int zone;
    final ExecutorService worker = Executors.newSingleThreadExecutor();
    volatile long busyUntilNs = 0;
    final LinkedHashMap<Integer, Boolean> cache = new LinkedHashMap<Integer, Boolean>(16, 0.75f, true);
    final ConcurrentHashMap<Id, Known> known = new ConcurrentHashMap<Id, Known>();
    final ConcurrentHashMap<Id, Long> lastSentMs = new ConcurrentHashMap<Id, Long>();
    final ConcurrentHashMap<Long, Pending> pending = new ConcurrentHashMap<Long, Pending>();
    final Exp3Selector routeSel = new Exp3Selector(), placeSel = new Exp3Selector();
    final Random rnd;
    volatile Policy policy = Policy.EKKO;
    volatile int phase = -1;
    final Recorder rec;
    // overhead counters
    final AtomicLong piggyback = new AtomicLong(), standalone = new AtomicLong(), msgsSent = new AtomicLong();

    public NodeApp(PastryNode n, Recorder rec, long seed) {
      super(n, "ekkoflex-proto", 0, new WrapDeser(n));
      register();
      this.zone = zoneOf(n.getLocalHandle());
      this.rec = rec;
      this.rnd = new Random(seed ^ n.getNodeId().hashCode());
    }

    // --- state -----------------------------------------------------------------
    double backlogMs() { return Math.max(0, (busyUntilNs - System.nanoTime()) / 1e6); }

    StateRec myState() {
      piggyback.incrementAndGet();
      return new StateRec((float) backlogMs(), (float) (1.0 / SVC_MEAN_MS), System.currentTimeMillis());
    }

    /** Functions this node has dispatched to each neighbor (local LRU estimate of the neighbor's image cache). */
    final ConcurrentHashMap<Id, LinkedHashMap<Integer, Boolean>> dispatched = new ConcurrentHashMap<Id, LinkedHashMap<Integer, Boolean>>();
    void noteDispatch(Id v, int func) {
      LinkedHashMap<Integer, Boolean> m = dispatched.get(v);
      if (m == null) { m = new LinkedHashMap<Integer, Boolean>(16, 0.75f, true); dispatched.put(v, m); }
      synchronized (m) {
        m.put(func, Boolean.TRUE);
        if (m.size() > CACHE_SIZE) { Iterator<Integer> it = m.keySet().iterator(); it.next(); it.remove(); }
      }
    }

    void absorb(NodeHandle from, StateRec st) {
      if (from == null || st == null) return;
      Known k = known.get(from.getNodeId());
      if (k == null) { k = new Known(); known.put(from.getNodeId(), k); }
      k.rec = st;
      k.recvAtMs = System.currentTimeMillis();
    }

    /** Observed backlog, or NaN if the record is missing or older than T_stale = 5 T_ref. */
    double observedBacklog(NodeHandle v) {
      if (v.getNodeId().equals(getNodeId())) return backlogMs();
      Known k = known.get(v.getNodeId());
      if (k == null || k.rec == null || System.currentTimeMillis() - k.recvAtMs > 5 * TREF_MS) return Double.NaN;
      return k.rec.backlogMs;
    }

    /** Observed backlogs of a candidate set; unavailable entries get the mean of the available ones. */
    double[] observedBacklogs(List<NodeHandle> c) {
      double[] q = new double[c.size()];
      double s = 0; int n = 0;
      for (int i = 0; i < q.length; i++) { q[i] = observedBacklog(c.get(i)); if (!Double.isNaN(q[i])) { s += q[i]; n++; } }
      double avg = n == 0 ? 0.0 : s / n;
      for (int i = 0; i < q.length; i++) if (Double.isNaN(q[i])) q[i] = avg;
      return q;
    }

    boolean observedCached(NodeHandle v, int func) {
      if (v.getNodeId().equals(getNodeId())) { synchronized (cache) { return cache.containsKey(func); } }
      LinkedHashMap<Integer, Boolean> m = dispatched.get(v.getNodeId());
      if (m == null) return false;
      synchronized (m) { return m.containsKey(func); }
    }

    /** Send after the emulated one-way link latency. */
    void sendDelayed(final NodeHandle dest, final Message m) {
      msgsSent.incrementAndGet();
      lastSentMs.put(dest.getNodeId(), System.currentTimeMillis());
      if (dest.getNodeId().equals(getNodeId())) { DELAY.execute(new Runnable() { public void run() { deliverLocal(m); } }); return; }
      double d = linkMs(zone, zoneOf(dest));
      DELAY.schedule(new Runnable() { public void run() { routeMsgDirect(dest, m, null); } }, (long) (d * 1000), TimeUnit.MICROSECONDS);
    }

    void deliverLocal(Message m) { messageForAppl(m); }

    // --- execution model -----------------------------------------------------------
    double sampleSvc() {
      double mu = Math.log(SVC_MEAN_MS) - 0.5 * SVC_SIGMA * SVC_SIGMA;
      return Math.max(0.1, Math.exp(mu + SVC_SIGMA * rnd.nextGaussian()));
    }

    /** Enqueue work of the given service time; returns the queueing delay it will see (ms). */
    synchronized double enqueue(final double svcMs, final Runnable after) {
      long now = System.nanoTime();
      long start = Math.max(now, busyUntilNs);
      double qMs = (start - now) / 1e6;
      busyUntilNs = start + (long) (svcMs * 1e6);
      final long endNs = busyUntilNs;
      final int ph = phase;
      worker.execute(new Runnable() {
        public void run() {
          if (ph != phase) return; // work left over from a finished phase is discarded
          // deadline-based: wait until the computed completion time, so timer overshoot does not accumulate
          for (long w = endNs - System.nanoTime(); w > 0; w = endNs - System.nanoTime()) LockSupport.parkNanos(w);
          if (ph == phase) after.run();
        }
      });
      return qMs;
    }

    boolean touchCache(int func) {
      synchronized (cache) {
        boolean hit = cache.containsKey(func);
        cache.put(func, Boolean.TRUE);
        if (cache.size() > CACHE_SIZE) { Iterator<Integer> it = cache.keySet().iterator(); it.next(); it.remove(); }
        return !hit;
      }
    }

    // --- candidate sets ------------------------------------------------------------
    List<NodeHandle> neighbors() {
      LinkedHashMap<Id, NodeHandle> out = new LinkedHashMap<Id, NodeHandle>();
      LeafSet ls = getLeafSet();
      for (NodeHandle h : ls.getUniqueSet()) if (h.isAlive()) out.put(h.getNodeId(), h);
      RoutingTable rt = getRoutingTable();
      for (int r = 0; r < rt.numRows(); r++) {
        RouteSet[] row = rt.getRow(r);
        if (row == null) continue;
        for (RouteSet rs : row) {
          if (rs == null) continue;
          for (int i = 0; i < rs.size(); i++) { NodeHandle h = rs.get(i); if (h != null && h.isAlive()) out.put(h.getNodeId(), h); }
        }
      }
      out.remove(getNodeId());
      return new ArrayList<NodeHandle>(out.values());
    }

    boolean leafCovers(Id key) {
      LeafSet ls = getLeafSet();
      if (ls.overlaps()) return true;
      if (ls.ccwSize() == 0 || ls.cwSize() == 0) return true;
      return key.isBetween(ls.get(-ls.ccwSize()).getNodeId(), ls.get(ls.cwSize()).getNodeId());
    }

    /** Progress candidates: routing-table slot entries for the next digit plus leaf-set members with a longer prefix. */
    List<NodeHandle> progressCands(Id key) {
      int p = pfx(getNodeId(), key);
      LinkedHashMap<Id, NodeHandle> out = new LinkedHashMap<Id, NodeHandle>();
      RoutingTable rt = getRoutingTable();
      if (p < rt.numRows()) {
        RouteSet rs = rt.getRow(p)[digitAt(key, p)];
        if (rs != null) for (int i = 0; i < rs.size(); i++) { NodeHandle h = rs.get(i); if (h != null && h.isAlive()) out.put(h.getNodeId(), h); }
      }
      for (NodeHandle h : getLeafSet().getUniqueSet())
        if (h.isAlive() && pfx(h.getNodeId(), key) > p) out.put(h.getNodeId(), h);
      out.remove(getNodeId());
      return new ArrayList<NodeHandle>(out.values());
    }

    NodeHandle deterministicProgress(List<NodeHandle> c, Id key) {
      NodeHandle best = null;
      int bp = -1;
      for (NodeHandle h : c) {
        int q = pfx(h.getNodeId(), key);
        if (best == null || q > bp || (q == bp && h.getNodeId().distance(key).compareTo(best.getNodeId().distance(key)) < 0)) { best = h; bp = q; }
      }
      return best;
    }

    double routeCost(NodeHandle v, double q, Id key, int func, int maxP) {
      double link = linkMs(zone, zoneOf(v));
      double prog = PROGRESS_SCALE_MS * (maxP - pfx(v.getNodeId(), key)) / (double) Math.max(1, maxP);
      return q + LAM_C * link + LAM_P * prog;
    }

    double placeCost(NodeHandle v, double q, int func) {
      double link = v.getNodeId().equals(getNodeId()) ? 0.0 : linkMs(zone, zoneOf(v));
      double cold = observedCached(v, func) ? 0.0 : COLD_MS;
      return q + LAM_C * link + LAM_S * cold;
    }

    NodeHandle select(Policy pol, Exp3Selector sel, List<NodeHandle> c, double[] cost, long[] tokenOut) {
      int n = c.size();
      if (n == 1) return c.get(0);
      switch (pol) {
        case GREEDY: { int b = 0; for (int i = 1; i < n; i++) if (cost[i] < cost[b]) b = i; return c.get(b); }
        case PO2: {
          int i = rnd.nextInt(n), j = rnd.nextInt(n - 1); if (j >= i) j++;
          double[] q = observedBacklogs(c);
          return q[i] <= q[j] ? c.get(i) : c.get(j);
        }
        case EKKOFLEX: {
          double[] pr = new double[1];
          int k = sel.pick(c, cost, rnd, pr);
          long tok = TOKEN.incrementAndGet();
          double l = c.get(k).getNodeId().equals(getNodeId()) ? 0.0 : linkMs(zone, zoneOf(c.get(k)));
          pending.put(tok, new Pending(sel, c.get(k).getNodeId(), pr[0], l));
          tokenOut[0] = tok;
          return c.get(k);
        }
        default: return c.get(0);
      }
    }

    // --- message handling ------------------------------------------------------------
    @Override
    public void messageForAppl(Message msg) {
      if (msg instanceof Req) { final Req r = (Req) msg; absorb(r.from, r.st); ackHop(r.from, r.tok); onReq(r); return; }
      if (msg instanceof Exec) { final Exec e = (Exec) msg; absorb(e.from, e.st); ackHop(e.from, e.tok); onExec(e); return; }
      if (msg instanceof HopAck) {
        HopAck a = (HopAck) msg; absorb(a.from, a.st);
        Pending p = pending.remove(a.token);
        if (p != null && a.st != null) p.sel.observe(p.cand, a.st.backlogMs + p.linkMs, p.prob);
        return;
      }
      if (msg instanceof StateMsg) { StateMsg s = (StateMsg) msg; absorb(s.from, s.st); return; }
      if (msg instanceof Done) { rec.done((Done) msg); }
    }


    void ackHop(NodeHandle to, long token) {
      if (to == null || to.getNodeId().equals(getNodeId())) {
        if (token != 0) { Pending p = pending.remove(token); if (p != null) p.sel.observe(p.cand, backlogMs(), p.prob); }
        return;
      }
      sendDelayed(to, new HopAck(getAddress(), token, myState(), getNodeHandle()));
    }

    void onReq(final Req r) {
      if (r.phase != phase) return; // stale request from a finished phase
      final double fwd = -Math.log(1 - rnd.nextDouble()) * FWD_MEAN_MS;
      final double[] q = new double[1];
      q[0] = enqueue(fwd, new Runnable() { public void run() { forward(r, q[0]); } });
    }

    void forward(Req r, double qMs) {
      double fq = r.fwdQueueMs + qMs;
      Policy pol = policy;
      if (isClosest(r.key)) { place(r, fq); return; }
      NodeHandle next;
      if (leafCovers(r.key)) {
        LeafSet ls = getLeafSet();
        next = ls.get(ls.mostSimilar(r.key));
        if (next == null || next.getNodeId().equals(getNodeId())) { place(r, fq); return; }
        send(next, r, fq, 0);
        return;
      }
      List<NodeHandle> all = progressCands(r.key);
      if (all.isEmpty()) { // Pastry rare case: any numerically closer node
        for (NodeHandle h : neighbors())
          if (pfx(h.getNodeId(), r.key) >= pfx(getNodeId(), r.key)
              && h.getNodeId().distance(r.key).compareTo(getNodeId().distance(r.key)) < 0) all.add(h);
        if (all.isEmpty()) { place(r, fq); return; }
      }
      List<NodeHandle> inZone = new ArrayList<NodeHandle>();
      for (NodeHandle h : all) if (zoneOf(h) == zone) inZone.add(h);
      long[] tok = new long[1];
      if (inZone.isEmpty()) {
        // Boundary rule: walk inside the zone to the node closest to the key (local greedy search for B(z,k)),
        // then leave the zone with one deterministic progress hop.
        int p = pfx(getNodeId(), r.key);
        NodeHandle b = null;
        for (NodeHandle h : neighbors()) {
          if (zoneOf(h) != zone || pfx(h.getNodeId(), r.key) < p) continue;
          if (h.getNodeId().distance(r.key).compareTo((b == null ? getNodeId() : b.getNodeId()).distance(r.key)) < 0) b = h;
        }
        next = b != null ? b : deterministicProgress(all, r.key);
      } else if (pol == Policy.EKKO) {
        next = deterministicProgress(inZone, r.key);
      } else {
        int maxP = 0;
        for (NodeHandle h : inZone) maxP = Math.max(maxP, pfx(h.getNodeId(), r.key));
        double[] cost = new double[inZone.size()];
        double[] qs = observedBacklogs(inZone);
        for (int i = 0; i < cost.length; i++) cost[i] = routeCost(inZone.get(i), qs[i], r.key, r.func, maxP);
        next = select(pol, routeSel, inZone, cost, tok);
      }
      send(next, r, fq, tok[0]);
    }

    void send(NodeHandle next, Req r, double fq, long tok) {
      int cross = r.cross + (zoneOf(next) != zone ? 1 : 0);
      sendDelayed(next, new Req(getAddress(), r.reqId, r.key, r.func, r.ingress, r.t0Ms, r.hops + 1, cross, fq, r.phase,
          myState(), getNodeHandle(), tok));
    }

    void place(Req r, double fq) {
      Policy pol = policy;
      Req r2 = new Req(getAddress(), r.reqId, r.key, r.func, r.ingress, r.t0Ms, r.hops, r.cross, fq, r.phase, null, null, 0);
      if (pol == Policy.EKKO) { onExec(new Exec(getAddress(), r2, getNodeHandle(), null, null, 0)); return; }
      List<NodeHandle> c = new ArrayList<NodeHandle>();
      c.add(getNodeHandle());
      List<NodeHandle> ls = new ArrayList<NodeHandle>();
      for (NodeHandle h : getLeafSet().getUniqueSet()) if (h.isAlive() && zoneOf(h) == zone && !h.getNodeId().equals(getNodeId())) ls.add(h);
      final Id me = getNodeId();
      Collections.sort(ls, new Comparator<NodeHandle>() { public int compare(NodeHandle a, NodeHandle b) {
        return a.getNodeId().distance(me).compareTo(b.getNodeId().distance(me)); } });
      for (int i = 0; i < Math.min(NB_SIZE, ls.size()); i++) c.add(ls.get(i));
      double[] cost = new double[c.size()];
      double[] qs = observedBacklogs(c);
      for (int i = 0; i < cost.length; i++) cost[i] = placeCost(c.get(i), qs[i], r.func);
      long[] tok = new long[1];
      NodeHandle ex = select(pol, placeSel, c, cost, tok);
      if (ex.getNodeId().equals(getNodeId())) {
        if (tok[0] != 0) { Pending p = pending.remove(tok[0]); if (p != null) p.sel.observe(p.cand, backlogMs(), p.prob); }
        onExec(new Exec(getAddress(), r2, getNodeHandle(), null, null, 0));
        return;
      }
      noteDispatch(ex.getNodeId(), r.func);
      sendDelayed(ex, new Exec(getAddress(), r2, getNodeHandle(), myState(), getNodeHandle(), tok[0]));
    }

    void onExec(final Exec e) {
      final Req r = e.r;
      if (r.phase != phase) return;
      final boolean cold = touchCache(r.func);
      final double svc = sampleSvc() + (cold ? COLD_MS : 0.0);
      final boolean atRoot = e.root.getNodeId().equals(getNodeId());
      final double[] q = new double[1];
      q[0] = enqueue(svc, new Runnable() { public void run() {
        Done d = new Done(getAddress(), r.reqId, r.t0Ms, r.hops, r.cross, r.fwdQueueMs, q[0], svc, cold, atRoot, r.phase);
        if (r.ingress.getNodeId().equals(getNodeId())) rec.done(d); else sendDelayed(r.ingress, d);
      } });
    }

    /** Standalone state messages on links idle for T_ref. */
    void refresh(long trefMs) {
      long now = System.currentTimeMillis();
      for (NodeHandle h : neighbors()) {
        Long last = lastSentMs.get(h.getNodeId());
        if (last == null || now - last >= trefMs) { standalone.incrementAndGet(); sendDelayed(h, new StateMsg(getAddress(), myState(), getNodeHandle())); }
      }
    }

    void resetPhase(int ph, Policy pol) {
      phase = ph; policy = pol; busyUntilNs = System.nanoTime(); routeSel.reset(); placeSel.reset(); pending.clear();
      synchronized (cache) { cache.clear(); }
      dispatched.clear(); known.clear();
      piggyback.set(0); standalone.set(0); msgsSent.set(0);
    }

    void inject(long reqId, Id key, int func) {
      Req r = new Req(getAddress(), reqId, key, func, getNodeHandle(), System.currentTimeMillis(), 0, 0, 0.0, phase, null, null, 0);
      onReq(r);
    }
  }

  // ------------------------------------------------------------------ recorder
  static class Recorder {
    final PrintWriter out;
    final ConcurrentHashMap<Long, long[]> issued = new ConcurrentHashMap<Long, long[]>();
    Recorder(File f) throws IOException {
      out = new PrintWriter(new BufferedWriter(new FileWriter(f)));
      out.println("phase,req_id,ok,latency_ms,hops,cross,fwd_queue_ms,exec_queue_ms,svc_ms,cold,at_root,t_issue_ms");
    }
    void issue(long id, int phase) { issued.put(id, new long[]{System.currentTimeMillis(), phase}); }
    synchronized void done(Done d) {
      long[] x = issued.remove(d.reqId);
      if (x == null) return;
      long now = System.currentTimeMillis();
      out.printf(Locale.ROOT, "%d,%d,1,%.3f,%d,%d,%.3f,%.3f,%.3f,%d,%d,%d%n", d.phase, d.reqId, (double) (now - x[0]), d.hops, d.cross,
          d.fwdQueueMs, d.execQueueMs, d.svcMs, d.cold ? 1 : 0, d.atRoot ? 1 : 0, x[0]);
    }
    synchronized void flushTimeouts(int phase) {
      for (Iterator<Map.Entry<Long, long[]>> it = issued.entrySet().iterator(); it.hasNext(); ) {
        Map.Entry<Long, long[]> e = it.next();
        if (e.getValue()[1] == phase) { out.printf(Locale.ROOT, "%d,%d,0,,,,,,,,,%d%n", phase, e.getKey(), e.getValue()[0]); it.remove(); }
      }
      out.flush();
    }
  }

  // ------------------------------------------------------------------ main
  public static void main(String[] args) {
    try { run(args); } catch (Throwable t) { t.printStackTrace(); System.exit(1); }
  }

  static void run(String[] args) throws Exception {
    String bindIp = arg(args, "--bindIp", "127.0.0.1");
    int zone = Integer.parseInt(arg(args, "--zone", "0"));
    int nodes = Integer.parseInt(arg(args, "--nodes", "8"));
    BASE_PORT = Integer.parseInt(arg(args, "--basePort", "20000"));
    int port = Integer.parseInt(arg(args, "--port", String.valueOf(BASE_PORT + 1000 * zone)));
    String bootIp = arg(args, "--bootstrapIp", bindIp);
    int bootPort = Integer.parseInt(arg(args, "--bootstrapPort", String.valueOf(BASE_PORT)));
    long startAt = Long.parseLong(arg(args, "--startAt", "0"));
    double rate = Double.parseDouble(arg(args, "--rate", "100")); // req/s injected by this JVM
    int phaseSec = Integer.parseInt(arg(args, "--phaseSec", "40"));
    int gapSec = Integer.parseInt(arg(args, "--gapSec", "8"));
    String[] phases = arg(args, "--phases", "EKKO:100,GREEDY:100,PO2:100,EKKOFLEX:100").split(",");
    long seed = Long.parseLong(arg(args, "--seed", "1"));
    String outDir = arg(args, "--out", "proto_out");
    INTRA_MS = Double.parseDouble(arg(args, "--intraMs", "5"));
    INTER_MS = Double.parseDouble(arg(args, "--interMs", "50"));
    String zm = arg(args, "--zoneMap", "");
    if (!zm.isEmpty()) {
      ZONE_MAP = new HashMap<String, Integer>();
      for (String line : java.nio.file.Files.readAllLines(new File(zm).toPath())) {
        String[] t = line.trim().split("\\s+");
        if (t.length == 2) ZONE_MAP.put(t[0], Integer.parseInt(t[1]));
      }
    }

    Environment env = new Environment();
    env.getParameters().setInt("pastry_rtMax", 3);
    env.getParameters().setBoolean("pastry_socket_allow_loopback", true);
    env.getParameters().setString("loglevel", "WARNING");
    // FreePastry defaults (30-message writer queue, 300 open sockets per JVM) drop or stall messages when one JVM hosts
    // many nodes; raise them so that the transport is not the bottleneck.
    env.getParameters().setInt("pastry_socket_writer_max_queue_length", 100000);
    env.getParameters().setInt("pastry_socket_scm_max_open_sockets", 20000);
    env.getParameters().setInt("pastry_socket_scm_max_open_source_routes", 1000);
    InetAddress bind = InetAddress.getByName(bindIp);
    SocketPastryNodeFactory factory = new SocketPastryNodeFactory(new RandomNodeIdFactory(env), bind, port, env);
    InetSocketAddress boot = new InetSocketAddress(InetAddress.getByName(bootIp), bootPort);
    final List<InetSocketAddress> boots = new ArrayList<InetSocketAddress>();
    boots.add(boot);
    for (String bp : arg(args, "--extraBootstraps", "").split(",")) { // host:port list of already-joined nodes
      if (bp.trim().isEmpty()) continue;
      String[] hp = bp.trim().split(":");
      boots.add(new InetSocketAddress(InetAddress.getByName(hp[0]), Integer.parseInt(hp[1])));
    }
    new File(outDir).mkdirs();
    Recorder rec = new Recorder(new File(outDir, "zone" + zone + "_" + bindIp + "_" + port + ".csv"));

    final List<NodeApp> apps = new ArrayList<NodeApp>();
    InetSocketAddress lastJoined = null;
    int created = 0;
    for (int i = 0; i < nodes; i++) {
      boolean ok = false;
      for (int attempt = 0; attempt < 4 && !ok; attempt++) {
        // a node whose join fails is discarded and replaced by a fresh node on the next port
        PastryNode n = factory.newNode();
        int myPort = port + created++;
        boolean first = (bindIp.equals(bootIp) && myPort == bootPort);
        // one bootstrap per attempt (booting from a list probes every entry and makes joins slow)
        List<InetSocketAddress> bl = new ArrayList<InetSocketAddress>();
        if (attempt == 0) bl.add(lastJoined != null ? lastJoined : boots.get(boots.size() - 1));
        else bl.add(boots.get((attempt - 1) % boots.size()));
        n.getBootstrapper().boot(first ? null : bl);
        try {
          waitReady(n, 45000);
          ok = true;
          apps.add(new NodeApp(n, rec, seed * 1000 + zone * 100 + i));
          lastJoined = new InetSocketAddress(bind, myPort);
          System.out.println("ready zone=" + zone + " node=" + i + " id=" + n.getNodeId() + " port=" + myPort);
        } catch (RuntimeException e) {
          System.out.println("join retry " + attempt + " node=" + i + " port=" + myPort);
          try { n.destroy(); } catch (Exception ignore) { }
        }
      }
      if (!ok) throw new RuntimeException("join failed for node " + i);
    }

    // Workload: keys bound to functions (Zipf popularity), identical across JVMs given the seed.
    Random keyRnd = new Random(seed);
    Id[][] keys = new Id[FUNCS][KEYS_PER_FUNC];
    for (int f = 0; f < FUNCS; f++) for (int j = 0; j < KEYS_PER_FUNC; j++) {
      byte[] b = new byte[20]; keyRnd.nextBytes(b); keys[f][j] = Id.build(b);
    }
    double[] cdf = new double[FUNCS];
    double s = 0;
    for (int f = 0; f < FUNCS; f++) { s += 1.0 / Math.pow(f + 1, ZIPF); cdf[f] = s; }
    for (int f = 0; f < FUNCS; f++) cdf[f] /= s;

    System.out.println("zone_ready zone=" + zone + " nodes=" + nodes);
    String startFile = arg(args, "--startFile", "");
    if (!startFile.isEmpty()) { // wait for the launcher to publish the common start time once every zone is ready
      File sf = new File(startFile);
      while (startAt == 0) {
        if (sf.exists()) { String t = new String(java.nio.file.Files.readAllBytes(sf.toPath())).trim(); if (!t.isEmpty()) startAt = Long.parseLong(t); }
        if (startAt == 0) Thread.sleep(200);
      }
    }
    if (startAt == 0) startAt = System.currentTimeMillis() + 20000;
    System.out.println("startAt=" + startAt + " phases=" + Arrays.toString(phases));
    Random wl = new Random(seed * 7919 + port);
    PrintWriter ov = new PrintWriter(new FileWriter(new File(outDir, "overhead_zone" + zone + "_" + bindIp + "_" + port + ".csv")));
    ov.println("phase,policy,tref_ms,nodes,seconds,state_records,standalone_msgs,msgs_sent");

    for (int ph = 0; ph < phases.length; ph++) {
      String[] pt = phases[ph].split(":");
      final Policy pol = Policy.valueOf(pt[0]);
      final long tref = Long.parseLong(pt[1]);
      TREF_MS = tref;
      long t0 = startAt + (long) ph * (phaseSec + gapSec) * 1000L;
      sleepUntil(t0);
      for (NodeApp a : apps) a.resetPhase(ph, pol);
      ScheduledFuture<?> refresher = DELAY.scheduleAtFixedRate(new Runnable() { public void run() {
        for (NodeApp a : apps) a.refresh(tref);
      } }, tref, Math.max(1, tref / 2), TimeUnit.MILLISECONDS);
      long end = t0 + phaseSec * 1000L;
      long next = System.nanoTime();
      long seq = 0;
      while (System.currentTimeMillis() < end) {
        next += (long) (-Math.log(1 - wl.nextDouble()) / rate * 1e9);
        long w = next - System.nanoTime();
        if (w > 0) LockSupport.parkNanos(w);
        double u = wl.nextDouble();
        int f = 0;
        while (f < FUNCS - 1 && cdf[f] < u) f++;
        Id key = keys[f][wl.nextInt(KEYS_PER_FUNC)];
        NodeApp ing = apps.get(wl.nextInt(apps.size()));
        long id = ((long) zone << 48) | ((long) (port & 0xffff) << 32) | (seq++);
        rec.issue(id, ph);
        ing.inject(id, key, f);
      }
      refresher.cancel(false);
      sleepUntil(end + (gapSec - 2) * 1000L);
      rec.flushTimeouts(ph);
      long sr = 0, sa = 0, ms = 0;
      for (NodeApp a : apps) { sr += a.piggyback.get(); sa += a.standalone.get(); ms += a.msgsSent.get(); }
      ov.printf(Locale.ROOT, "%d,%s,%d,%d,%d,%d,%d,%d%n", ph, pol, tref, apps.size(), phaseSec, sr, sa, ms);
      ov.flush();
      System.out.println("phase " + ph + " " + pol + " tref=" + tref + " done");
    }
    rec.out.close();
    ov.close();
    System.out.println("finished");
    System.exit(0);
  }

  static void sleepUntil(long t) throws InterruptedException { long d = t - System.currentTimeMillis(); if (d > 0) Thread.sleep(d); }

  static void waitReady(PastryNode n, int timeoutMs) throws InterruptedException {
    long start = System.currentTimeMillis();
    synchronized (n) {
      while (!n.isReady()) {
        if (System.currentTimeMillis() - start > timeoutMs) throw new RuntimeException("not ready: " + n);
        n.wait(200);
      }
    }
  }

  static String arg(String[] a, String k, String d) {
    for (int i = 0; i < a.length - 1; i++) if (a[i].equals(k)) return a[i + 1];
    return d;
  }
}
