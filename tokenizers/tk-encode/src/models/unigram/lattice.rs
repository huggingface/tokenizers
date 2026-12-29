use dary_heap::QuaternaryHeap;
use rand::distr::weighted::WeightedIndex;
use rand::{prelude::*, rng};
use std::cmp::{Ordering, min};
use std::rc::Rc;

#[inline]
fn utf8_char_width(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if lead < 0xE0 {
        2
    } else if lead < 0xF0 {
        3
    } else {
        4
    }
}

type HypothesisRef = Rc<Hypothesis>;
type Agenda = QuaternaryHeap<Hypothesis>;

#[derive(Debug, Default)]
struct ArenaBuffer {
    data: Vec<u32>,
    offsets: Vec<u32>,
    fill: Vec<u32>,
}

impl ArenaBuffer {
    fn build(
        &mut self,
        slots: usize,
        node_count: usize,
        mut position_of: impl FnMut(usize) -> Option<usize>,
    ) {
        self.offsets.clear();
        self.offsets.resize(slots + 1, 0);

        for node_index in 0..node_count {
            if let Some(position) = position_of(node_index) {
                self.offsets[position + 1] += 1;
            }
        }
        for slot in 0..slots {
            self.offsets[slot + 1] += self.offsets[slot];
        }

        self.data.resize(self.offsets[slots] as usize, 0);
        self.fill.clear();
        self.fill.extend_from_slice(&self.offsets[..slots]);
        for node_index in 0..node_count {
            if let Some(position) = position_of(node_index) {
                let destination = self.fill[position] as usize;
                self.data[destination] = node_index as u32;
                self.fill[position] += 1;
            }
        }
    }

    fn invalidate(&mut self) {
        self.offsets.clear();
    }

    fn is_built_for(&self, slots: usize) -> bool {
        self.offsets.len() == slots + 1
    }

    fn at(&self, position: usize) -> &[u32] {
        let start = self.offsets[position] as usize;
        let end = self.offsets[position + 1] as usize;
        &self.data[start..end]
    }
}

struct Hypothesis {
    node_id: usize,
    next: Option<HypothesisRef>,
    f_score: f64,
    g_score: f64,
}
impl Hypothesis {
    pub fn new(node_id: usize, next: Option<HypothesisRef>, f_score: f64, g_score: f64) -> Self {
        Self {
            node_id,
            next,
            f_score,
            g_score,
        }
    }
}
impl PartialEq for Hypothesis {
    fn eq(&self, other: &Self) -> bool {
        self.f_score == other.f_score
    }
}
impl Eq for Hypothesis {}
impl PartialOrd for Hypothesis {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
// TODO Maybe use Ordered Floats (https://docs.rs/ordered-float/1.0.2/ordered_float/)
impl Ord for Hypothesis {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.f_score < other.f_score {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    }
}

/// Structure to implement Viterbi algorithm to find the best encoding, or sample
/// from all possible encodings of a given sentence.
///
/// Internal layout (changed from the `Rc<RefCell<Node>>` version, so low-level
/// users cannot rely on the old `begin_nodes`/`end_nodes` vectors of node refs):
/// nodes are plain values in `nodes` (0 = BOS, 1 = EOS, then inserted nodes),
/// begin/end indexes are packed `ArenaBuffer`s of node indices, and the
/// Viterbi/forward-backward state lives in parallel arrays indexed by node
/// index or byte position instead of on each node.
/// Public for tk-train, which builds lattices to train Unigram.
#[derive(Debug)]
#[doc(hidden)]
pub struct Lattice<'a> {
    pub(super) sentence: &'a str,
    len: usize,
    pub(super) nodes: Vec<Node>,
    begin_nodes: ArenaBuffer,
    end_nodes: ArenaBuffer,
    /// Start offsets recorded by the caller as it inserts nodes in start order
    /// (`populate_nodes` does), so the begin index needs no counting pass.
    /// Active only between `finish_begin_positions` and the next sentence
    /// change or full index build.
    begin_direct: Vec<u32>,
    begin_direct_active: bool,
    /// A second fill without a reset abandons the direct index for this
    /// sentence, so every read falls back to the arena over all nodes.
    begin_direct_dead: bool,
    /// Viterbi-only state, kept out of [`Node`] so the E-step touches 24 bytes per node.
    backtrace_score: Vec<f64>,
    /// Per-position forward accumulator (Viterbi score or marginal path
    /// flow) and the node that achieved the max.
    forward: Vec<f64>,
    back: Vec<u32>,
    beta: Vec<f64>,
    _bos_id: usize,
    _eos_id: usize,
}

/// The node ids starting at one position, see [`Lattice::begin_node_ids`].
pub(super) enum BeginNodes<'l> {
    Direct(std::ops::Range<u32>),
    Arena(&'l [u32]),
}

/// Node ids starting at `pos`: a plain range when `populate_nodes` recorded
/// the starts, the arena otherwise. Takes the fields rather than `&Lattice` so
/// a caller can keep mutating other fields while it iterates.
#[inline]
fn begin_node_ids<'l>(
    begin_nodes: &'l ArenaBuffer,
    begin_direct: &'l [u32],
    direct: bool,
    pos: usize,
) -> BeginNodes<'l> {
    if direct {
        BeginNodes::Direct(begin_direct[pos]..begin_direct[pos + 1])
    } else {
        BeginNodes::Arena(begin_nodes.at(pos))
    }
}

impl Iterator for BeginNodes<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        match self {
            BeginNodes::Direct(range) => range.next(),
            BeginNodes::Arena(items) => {
                let (&first, rest) = items.split_first()?;
                *items = rest;
                Some(first)
            }
        }
    }
}

impl std::fmt::Display for Lattice<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let slots = self.len + 1;
        let mut begin: Vec<Vec<String>> = vec![vec![]; slots];
        let mut end: Vec<Vec<String>> = vec![vec![]; slots];
        for (index, node) in self.nodes.iter().enumerate() {
            if index != 0 {
                begin[node.pos as usize].push(self.piece(node));
            }
            if index != 1 {
                end[node.pos as usize + node.length as usize].push(self.piece(node));
            }
        }
        f.debug_struct("Lattice")
            .field("sentence", &self.sentence)
            .field("begin_nodes", &begin)
            .field("end_nodes", &end)
            .finish()
    }
}

/// A node from the lattice, that helps reconstruct the underlying `String`.
///
/// Returned by `Lattice`'s methods, public with it. There is no per-node
/// `node_id`/`prev`/`backtrace_score` anymore: a node's identity is its index
/// in `Lattice.nodes`, and that state lives in the lattice's parallel arrays.
#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct Node {
    // Vocabulary id
    pub id: usize,
    // Byte offset where this node starts.
    pos: u32,
    // Length in bytes.
    length: u32,
    // Log probability of this piece.
    score: f64,
}

impl PartialEq for Node {
    fn eq(&self, other: &Node) -> bool {
        self.id == other.id
    }
}

impl Node {
    pub(crate) fn new(id: usize, pos: u32, length: u32, score: f64) -> Self {
        Self {
            id,
            pos,
            length,
            score,
        }
    }

    #[inline]
    fn start(&self) -> usize {
        self.pos as usize
    }

    #[inline]
    fn end(&self) -> usize {
        self.pos as usize + self.length as usize
    }
}

/// The `kMinusLogEpsilon` of sentencepiece: below this gap
/// `log(exp(x) + exp(y))` is `max(x, y)` within f64 precision.
const LOG_SUM_EXP_CUTOFF: f64 = 50.0;

/// Returns log(exp(x) + exp(y)).
/// if init_mode is true, returns log(exp(y)) == y.
/// log(\sum_i exp(a[i])) can be computed as
/// for (int i = 0; i < a.size(); ++i)
///   x = LogSumExp(x, a[i], i == 0);
#[inline]
fn log_sum_exp(x: f64, y: f64, init_mode: bool) -> f64 {
    if init_mode { y } else { log_add(x, y) }
}

/// `log(exp(x) + exp(y))`, with `-∞` as the identity so an uninitialized
/// accumulator folds a `-∞` candidate instead of producing NaN from `-∞ - -∞`.
#[inline]
fn log_add(x: f64, y: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        return y;
    }
    if y == f64::NEG_INFINITY {
        return x;
    }
    let (vmin, vmax) = if x > y { (y, x) } else { (x, y) };
    if vmax > vmin + LOG_SUM_EXP_CUTOFF {
        vmax
    } else {
        vmax + ((vmin - vmax).exp() + 1.0).ln()
    }
}

impl<'a> Lattice<'a> {
    pub fn from(sentence: &'a str, bos_id: usize, eos_id: usize) -> Self {
        let k_reserved_node_size = 16;
        // We are adding 2 tokens, bos and eos
        let mut lattice = Self {
            sentence,
            len: 0,
            nodes: Vec::with_capacity(k_reserved_node_size),
            begin_nodes: ArenaBuffer::default(),
            end_nodes: ArenaBuffer::default(),
            begin_direct: Vec::new(),
            begin_direct_active: false,
            begin_direct_dead: false,
            backtrace_score: Vec::new(),
            forward: Vec::new(),
            back: Vec::new(),
            beta: Vec::new(),
            _bos_id: bos_id,
            _eos_id: eos_id,
        };
        lattice.set_sentence(sentence);
        lattice
    }

    pub fn set_sentence(&mut self, sentence: &'a str) {
        self.nodes.clear();
        self.begin_nodes.invalidate();
        self.end_nodes.invalidate();
        self.begin_direct_active = false;
        self.begin_direct_dead = false;

        self.sentence = sentence;
        self.len = sentence.len();
        self.nodes.push(Node::new(self._bos_id, 0, 0, 0.0));
        self.nodes
            .push(Node::new(self._eos_id, self.len as u32, 0, 0.0));
    }

    // Test-only out-of-fill inserts; the trainer's fill path uses
    // `insert_for_fill` instead.
    #[cfg(test)]
    #[inline]
    pub(crate) fn insert(&mut self, pos: usize, length: usize, score: f64, id: usize) {
        self.nodes
            .push(Node::new(id, pos as u32, length as u32, score));
        // Any insert outside a fill invalidates the recorded direct ranges.
        self.begin_direct_active = false;
        if self.begin_nodes.is_built_for(self.len + 1) {
            self.begin_nodes.invalidate();
            self.end_nodes.invalidate();
        }
    }

    /// Drop the built begin/end indexes once, before a fill appends nodes
    /// via [`Self::insert_for_fill`]: the same invalidation `insert` does
    /// per node, hoisted out of the per-node path. Direct-range state is
    /// left to `note_begin_position`/`finish_begin_positions`, exactly as
    /// with `insert`.
    #[inline]
    pub(crate) fn begin_fill(&mut self) {
        if self.begin_nodes.is_built_for(self.len + 1) {
            self.begin_nodes.invalidate();
            self.end_nodes.invalidate();
        }
    }

    /// Append a node inside a fill started by [`Self::begin_fill`], whose
    /// caller manages the begin index (`note_begin_position` /
    /// `finish_begin_positions`); skips `insert`'s per-node checks.
    #[inline]
    pub(crate) fn insert_for_fill(&mut self, pos: usize, length: usize, score: f64, id: usize) {
        self.nodes
            .push(Node::new(id, pos as u32, length as u32, score));
    }

    /// Record where the nodes starting at `pos` begin. Callers that insert a
    /// position's nodes together (in ascending `pos`, as `populate_nodes`
    /// does) can then skip building the begin index from the nodes again.
    /// The first call for a sentence must be `pos == 0`.
    #[inline]
    pub(crate) fn note_begin_position(&mut self, pos: usize) {
        if self.begin_direct_dead {
            return;
        }
        if pos == 0 {
            // `nodes.len() > 2` (past BOS/EOS) also catches a second fill
            // after `ensure_nodes` cleared `begin_direct_active`.
            if self.begin_direct_active || self.nodes.len() > 2 {
                // A second fill on the same sentence: the recorded ranges
                // would hide the first fill's nodes. Abandon the direct
                // index so reads use the arena over every node, as nbest does.
                self.begin_direct_active = false;
                self.begin_direct_dead = true;
                return;
            }
            if self.begin_direct.len() < self.len + 1 {
                self.begin_direct.resize(self.len + 1, u32::MAX);
            }
            // Drop the previous sentence's records; this walk overwrites them.
            self.begin_direct[..=self.len].fill(u32::MAX);
        }
        self.begin_direct[pos] = self.nodes.len() as u32;
    }

    /// Close the positions recorded by [`Self::note_begin_position`] and make
    /// them the begin index until the next sentence change or full build.
    pub(crate) fn finish_begin_positions(&mut self) {
        if self.begin_direct_dead {
            return;
        }
        if self.begin_direct.len() < self.len + 2 {
            self.begin_direct.resize(self.len + 2, u32::MAX);
        }
        // Positions with no nodes get an empty range, so they take the start
        // of the next recorded position.
        let mut next = self.nodes.len() as u32;
        for pos in (0..=self.len).rev() {
            if self.begin_direct[pos] == u32::MAX {
                self.begin_direct[pos] = next;
            } else {
                next = self.begin_direct[pos];
            }
        }
        self.begin_direct[self.len + 1] = self.nodes.len() as u32;
        self.begin_direct_active = true;
    }

    pub(super) fn ensure_nodes(&mut self) {
        let slots = self.len + 1;
        if self.begin_nodes.is_built_for(slots) && self.end_nodes.is_built_for(slots) {
            return;
        }
        // The full begin index includes EOS, which the direct one leaves out.
        self.begin_direct_active = false;

        let nodes = &self.nodes;
        self.begin_nodes.build(slots, nodes.len(), |node_index| {
            (node_index != 0).then(|| nodes[node_index].start())
        });
        self.end_nodes.build(slots, nodes.len(), |node_index| {
            (node_index != 1).then(|| nodes[node_index].end())
        });
    }

    /// Build only the start index. The E-step walks nodes in start order and
    /// accumulates paths by end position, so it never needs the end index.
    pub(super) fn ensure_begin_nodes(&mut self) {
        if self.begin_direct_active {
            return;
        }
        let slots = self.len + 1;
        if self.begin_nodes.is_built_for(slots) {
            return;
        }
        let nodes = &self.nodes;
        self.begin_nodes.build(slots, nodes.len(), |node_index| {
            (node_index != 0).then(|| nodes[node_index].start())
        });
    }

    #[inline]
    pub(super) fn begin_nodes_at(&self, pos: usize) -> &[u32] {
        self.begin_nodes.at(pos)
    }

    #[allow(dead_code)]
    #[inline]
    pub(super) fn end_nodes_at(&self, pos: usize) -> &[u32] {
        self.end_nodes.at(pos)
    }

    pub fn viterbi(&mut self) -> Vec<Node> {
        let mut node_indices = Vec::new();
        self.viterbi_indices_into(&mut node_indices);
        node_indices
            .into_iter()
            .map(|node_id| self.nodes[node_id].clone())
            .collect()
    }

    /// Fill `token_ids` with the vocabulary IDs in the best segmentation.
    ///
    /// The output buffer is cleared and reused, avoiding per-node `Node` clones.
    pub fn viterbi_token_ids(&mut self, token_ids: &mut Vec<usize>) {
        self.viterbi_indices_into(token_ids);
        for node_id in token_ids {
            *node_id = self.nodes[*node_id].id;
        }
    }

    /// Fill `token_ids` with the vocabulary ids of the best segmentation and
    /// return its total score (the forward accumulator at the end, summed
    /// along the path in order), or `None` when no complete path exists.
    /// The output buffer is cleared and reused, like [`Self::viterbi_token_ids`].
    pub fn viterbi_with_score(&mut self, token_ids: &mut Vec<usize>) -> Option<f64> {
        token_ids.clear();
        if !self.populate_viterbi_backtrace::<false>() {
            return None;
        }
        let score = self.forward[self.len];
        let mut node_id = self.back[self.len];
        while node_id != u32::MAX {
            token_ids.push(self.nodes[node_id as usize].id);
            let start = self.nodes[node_id as usize].start();
            if start == 0 {
                break;
            }
            node_id = self.back[start];
        }
        token_ids.reverse();
        Some(score)
    }

    fn viterbi_indices_into(&mut self, results: &mut Vec<usize>) {
        results.clear();
        if !self.populate_viterbi_backtrace::<false>() {
            return;
        }
        let mut node_id = self.back[self.len];
        while node_id != u32::MAX {
            results.push(node_id as usize);
            let start = self.nodes[node_id as usize].start();
            if start == 0 {
                break;
            }
            node_id = self.back[start];
        }
        results.reverse();
    }

    /// `RECORD_BACKTRACE` is const-generic so the per-node score store
    /// (only `nbest` reads it) compiles out entirely on the Viterbi-only
    /// paths instead of costing a branch and a write per node.
    fn populate_viterbi_backtrace<const RECORD_BACKTRACE: bool>(&mut self) -> bool {
        if self.len == 0 {
            return false;
        }
        self.ensure_begin_nodes();
        let len = self.len;
        if RECORD_BACKTRACE && self.backtrace_score.len() < self.nodes.len() {
            self.backtrace_score.resize(self.nodes.len(), 0.0);
        }
        if self.forward.len() < len + 1 {
            self.forward.resize(len + 1, f64::NAN);
        }
        // `back` is sized independently: `populate_marginal` grows `forward`
        // on its own, so a later Viterbi call must not assume it followed.
        if self.back.len() < len + 1 {
            self.back.resize(len + 1, u32::MAX);
        }
        self.forward[..=len].fill(f64::NEG_INFINITY);
        self.back[..=len].fill(u32::MAX);
        self.forward[0] = 0.0;

        let bytes = self.sentence.as_bytes();
        let mut pos = 0;
        loop {
            // `forward[pos]` is final: every node ending here starts before it.
            let start_score = self.forward[pos];
            // An unreachable position has no path to extend; a `-∞` score is
            // a (zero-probability) path and still counts as reaching its end.
            if pos == 0 || self.back[pos] != u32::MAX {
                for beginning_node_id in begin_node_ids(
                    &self.begin_nodes,
                    &self.begin_direct,
                    self.begin_direct_active,
                    pos,
                ) {
                    let beginning_node_id = beginning_node_id as usize;
                    let candidate = start_score + self.nodes[beginning_node_id].score;
                    if RECORD_BACKTRACE {
                        self.backtrace_score[beginning_node_id] = candidate;
                    }
                    let end = self.nodes[beginning_node_id].end();
                    // A zero-length node (EOS in the arena begin index) ends
                    // where it starts; recording it as its own predecessor
                    // would loop the backtrace forever.
                    if end == pos {
                        continue;
                    }
                    if self.back[end] == u32::MAX || candidate > self.forward[end] {
                        self.forward[end] = candidate;
                        self.back[end] = beginning_node_id as u32;
                    }
                }
            }
            if pos == len {
                break;
            }
            pos += utf8_char_width(bytes[pos]);
        }
        self.back[len] != u32::MAX
    }

    pub(crate) fn piece(&self, node: &Node) -> String {
        self.sentence[node.start()..node.end()].to_owned()
    }

    pub fn nbest(&mut self, n: usize) -> Vec<Vec<Node>> {
        match n {
            0 => vec![],
            1 => vec![self.viterbi()],
            _ => {
                // The one empty segmentation, as for n == 1: the heap walk
                // below reads backtrace scores the empty walk never sized.
                if self.len == 0 {
                    return vec![vec![]];
                }
                self.ensure_nodes();
                let mut agenda: Agenda = QuaternaryHeap::new();
                let mut hypotheses: Vec<Vec<Node>> = vec![];
                let eos_id = self.begin_nodes_at(self.len)[0] as usize;
                let score = self.nodes[eos_id].score;
                let hypo = Hypothesis::new(eos_id, None, score, score);
                agenda.push(hypo);

                self.populate_viterbi_backtrace::<true>();

                while !agenda.is_empty() {
                    let top = Rc::new(agenda.pop().unwrap());
                    let node_id = top.node_id;
                    if self.nodes[node_id].id == self.bos_node().id {
                        let mut hypothesis = vec![];
                        let mut next = top.next.as_ref().unwrap();
                        while let Some(next_next) = &next.next {
                            hypothesis.push(self.nodes[next.node_id].clone());
                            next = next_next;
                        }
                        hypotheses.push(hypothesis);
                        if hypotheses.len() == n {
                            return hypotheses;
                        }
                    } else {
                        let end_pos = self.nodes[node_id].pos as usize;
                        for &ending_node_id in self.end_nodes.at(end_pos) {
                            let ending_node_id = ending_node_id as usize;
                            let f_score = self.backtrace_score[ending_node_id] + top.g_score;
                            let g_score = self.nodes[ending_node_id].score + top.g_score;
                            let hypothesis = Hypothesis::new(
                                ending_node_id,
                                Some(Rc::clone(&top)),
                                f_score,
                                g_score,
                            );
                            agenda.push(hypothesis);
                        }
                        let k_max_agenda_size = 100_000;
                        let k_min_agenda_size = 512;
                        if agenda.len() > k_max_agenda_size {
                            let mut new_agenda = QuaternaryHeap::new();
                            let len = min(k_min_agenda_size, n * 10);
                            for _i in 0..len {
                                new_agenda.push(agenda.pop().unwrap());
                            }
                            agenda = new_agenda;
                        }
                    }
                }
                hypotheses
            }
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn bos_node(&self) -> &Node {
        &self.nodes[0]
    }
    #[allow(dead_code)]
    pub(crate) fn eos_node(&self) -> &Node {
        &self.nodes[1]
    }

    /// Takes `&mut self` (unlike the old `&self` version) because the
    /// forward/backward buffers are reused across sentences. The partition
    /// function is computed backward from the end; expected counts are then
    /// propagated forward as probability flow through those conditional
    /// transitions.
    pub fn populate_marginal(&mut self, freq: f64, expected: &mut [f64]) -> f64 {
        self.ensure_begin_nodes();
        let len = self.len();
        let n_positions = len + 1;
        if self.beta.len() < n_positions {
            self.beta.resize(n_positions, 0.0);
        }
        if self.forward.len() < n_positions {
            self.forward.resize(n_positions, 0.0);
        }
        if self.back.len() < n_positions {
            self.back.resize(n_positions, u32::MAX);
        }

        // The backward log-sum needs only nodes grouped by start position;
        // building the end index would add work at every sentence length.
        self.beta[..=len].fill(f64::NEG_INFINITY);
        self.beta[len] = 0.0;
        self.back[..=len].fill(u32::MAX);
        self.back[len] = 0;
        let mut pos = len;
        loop {
            let mut any = false;
            let mut backward_score = f64::NEG_INFINITY;
            for beginning_node_id in begin_node_ids(
                &self.begin_nodes,
                &self.begin_direct,
                self.begin_direct_active,
                pos,
            ) {
                let beginning_node_id = beginning_node_id as usize;
                if beginning_node_id <= 1 {
                    continue;
                }
                let node = &self.nodes[beginning_node_id];
                let end = node.end();
                if end <= pos || end > len || self.back[end] == u32::MAX {
                    continue;
                }
                let candidate_score = node.score + self.beta[end];
                backward_score = if any {
                    log_add(backward_score, candidate_score)
                } else {
                    candidate_score
                };
                any = true;
            }
            if any {
                self.beta[pos] = backward_score;
                self.back[pos] = 0;
            }
            if pos == 0 {
                break;
            }
            pos -= 1;
            let bytes = self.sentence.as_bytes();
            while bytes[pos] & 0xC0 == 0x80 {
                pos -= 1;
            }
        }

        if self.back[0] == u32::MAX {
            return 0.0;
        }
        let sentence_log_sum = self.beta[0];

        // Differentiate the backward log-sum in a forward pass. `forward`
        // stores the probability mass reaching each position; each outgoing
        // edge distributes that mass according to its conditional posterior.
        self.forward[..=len].fill(0.0);
        self.forward[0] = 1.0;
        let bytes = self.sentence.as_bytes();
        let mut pos = 0;
        loop {
            let flow = self.forward[pos];
            if self.beta[pos] != f64::NEG_INFINITY {
                for beginning_node_id in begin_node_ids(
                    &self.begin_nodes,
                    &self.begin_direct,
                    self.begin_direct_active,
                    pos,
                ) {
                    let beginning_node_id = beginning_node_id as usize;
                    if beginning_node_id <= 1 {
                        continue;
                    }
                    let node = &self.nodes[beginning_node_id];
                    let end = node.end();
                    if end <= pos || end > len || self.back[end] == u32::MAX {
                        continue;
                    }
                    let edge_flow = flow * (node.score + self.beta[end] - self.beta[pos]).exp();
                    expected[node.id] += freq * edge_flow;
                    self.forward[end] += edge_flow;
                }
            }
            if pos == len {
                break;
            }
            pos += utf8_char_width(bytes[pos]);
        }
        freq * sentence_log_sum
    }

    pub(crate) fn sample(&mut self, theta: f64) -> Vec<Node> {
        self.ensure_nodes();
        let len = self.len();
        if len == 0 {
            return vec![];
        }
        let mut alpha = vec![0.0; self.nodes.len()];
        for pos in 0..=len {
            let ending_node_ids = self.end_nodes.at(pos);
            if ending_node_ids.is_empty() {
                continue;
            }
            let first_end = ending_node_ids[0] as usize;
            let beginning_node_ids = self.begin_nodes.at(pos);
            for &beginning_node_id in beginning_node_ids {
                let beginning_node_id = beginning_node_id as usize;
                for &ending_node_id in ending_node_ids {
                    let ending_node_id = ending_node_id as usize;
                    alpha[beginning_node_id] = log_sum_exp(
                        alpha[beginning_node_id],
                        theta * (self.nodes[ending_node_id].score + alpha[ending_node_id]),
                        ending_node_id == first_end,
                    );
                }
            }
        }

        let mut rng = rng();
        let mut results = Vec::new();
        let mut probs: Vec<f64> = vec![];
        let eos_id = self.begin_nodes.at(len)[0] as usize;
        let mut sentence_log_sum = alpha[eos_id];
        let mut node_id = eos_id;
        loop {
            probs.clear();
            let pos = self.nodes[node_id].pos as usize;
            let ending_node_ids = self.end_nodes.at(pos);
            for &ending_node_id in ending_node_ids {
                let ending_node_id = ending_node_id as usize;
                probs.push(
                    (alpha[ending_node_id] + theta * self.nodes[ending_node_id].score
                        - sentence_log_sum)
                        .exp(),
                )
            }
            let dist = WeightedIndex::new(&probs).unwrap();
            let choice = dist.sample(&mut rng);
            node_id = ending_node_ids[choice] as usize;
            if node_id == 0 {
                break;
            }
            sentence_log_sum = alpha[node_id];
            results.push(self.nodes[node_id].clone());
        }
        results.reverse();
        results
    }

    pub(crate) fn sample_nbest(&mut self, n: usize, theta: f64) -> Vec<Node> {
        let nbest_paths = self.nbest(n);
        if nbest_paths.is_empty() {
            return self.viterbi();
        }

        let mut probs: Vec<f64> = Vec::with_capacity(nbest_paths.len());
        for path in &nbest_paths {
            let path_score: f64 = path.iter().map(|node| node.score).sum();
            probs.push((theta * path_score).exp());
        }

        if let Ok(dist) = WeightedIndex::new(&probs) {
            let mut rng = rng();
            let index = dist.sample(&mut rng);
            nbest_paths[index].clone()
        } else {
            nbest_paths[0].clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use assert_approx_eq::assert_approx_eq;

    #[test]
    fn set_sentence() {
        let lattice = Lattice::from("", 1, 2);

        assert_eq!(lattice.len(), 0);

        let lattice = Lattice::from("", 1, 2);
        assert_eq!(lattice.len(), 0);
        assert_eq!(lattice.sentence, "");

        let mut lattice = Lattice::from("test", 1, 2);
        assert_eq!(lattice.len(), 4);
        assert_eq!(lattice.sentence, "test");

        let bos = lattice.bos_node().clone();
        let eos = lattice.eos_node().clone();

        assert_eq!(bos.id, 1);
        assert_eq!(eos.id, 2);
        lattice.ensure_nodes();
        assert_eq!(
            lattice.nodes[lattice.end_nodes_at(0)[0] as usize].id,
            bos.id
        );
        assert_eq!(
            lattice.nodes[lattice.begin_nodes_at(4)[0] as usize].id,
            eos.id
        );

        let lattice = Lattice::from("テストab", 1, 2);
        assert_eq!(lattice.len(), 11);
        assert_eq!(lattice.sentence, "テストab");
    }

    #[test]
    fn set_sentence_clears_previous_nodes() {
        let mut lattice = Lattice::from("abc", 1, 2);
        lattice.insert(0, 1, 1.0, 3);

        lattice.set_sentence("abc");

        assert_eq!(lattice.nodes.len(), 2);
        lattice.ensure_nodes();
        assert_eq!(
            (0..=lattice.len)
                .map(|p| lattice.begin_nodes_at(p).len())
                .sum::<usize>(),
            1
        );
        assert_eq!(
            (0..=lattice.len)
                .map(|p| lattice.end_nodes_at(p).len())
                .sum::<usize>(),
            1
        );

        lattice.insert(0, 1, 1.0, 3);
        lattice.set_sentence("a");

        assert_eq!(lattice.nodes.len(), 2);
        lattice.ensure_nodes();
        assert_eq!(lattice.begin_nodes.offsets.len() - 1, 2);
        assert_eq!(lattice.end_nodes.offsets.len() - 1, 2);
        assert_eq!(
            (0..=lattice.len)
                .map(|p| lattice.begin_nodes_at(p).len())
                .sum::<usize>(),
            1
        );
        assert_eq!(
            (0..=lattice.len)
                .map(|p| lattice.end_nodes_at(p).len())
                .sum::<usize>(),
            1
        );
    }

    #[test]
    fn insert_test() {
        let mut lattice = Lattice::from("ABあい", 1, 2);

        lattice.insert(0, 1, 0.0, 3);
        lattice.insert(1, 1, 0.0, 4);
        lattice.insert(2, 3, 0.0, 5);
        lattice.insert(5, 3, 0.0, 6);
        lattice.insert(0, 2, 0.0, 7);
        lattice.insert(1, 4, 0.0, 8);
        lattice.insert(2, 6, 0.0, 9);
        // 0 & 1 are bos and eos
        let node0 = lattice.nodes[2].clone();
        let node1 = lattice.nodes[3].clone();
        let node2 = lattice.nodes[4].clone();
        let node3 = lattice.nodes[5].clone();
        let node4 = lattice.nodes[6].clone();
        let node5 = lattice.nodes[7].clone();
        let node6 = lattice.nodes[8].clone();

        assert_eq!(lattice.piece(&node0), "A");
        assert_eq!(lattice.piece(&node1), "B");
        assert_eq!(lattice.piece(&node2), "あ");
        assert_eq!(lattice.piece(&node3), "い");
        assert_eq!(lattice.piece(&node4), "AB");
        assert_eq!(lattice.piece(&node5), "Bあ");
        assert_eq!(lattice.piece(&node6), "あい");

        assert_eq!(node0.pos, 0);
        assert_eq!(node1.pos, 1);
        assert_eq!(node2.pos, 2);
        assert_eq!(node3.pos, 5);
        assert_eq!(node4.pos, 0);
        assert_eq!(node5.pos, 1);
        assert_eq!(node6.pos, 2);

        assert_eq!(node0.length, 1);
        assert_eq!(node1.length, 1);
        assert_eq!(node2.length, 3);
        assert_eq!(node3.length, 3);
        assert_eq!(node4.length, 2);
        assert_eq!(node5.length, 4);
        assert_eq!(node6.length, 6);

        assert_eq!(lattice.bos_node().id, 1);
        assert_eq!(lattice.eos_node().id, 2);
        assert_eq!(node0.id, 3);
        assert_eq!(node1.id, 4);
        assert_eq!(node2.id, 5);
        assert_eq!(node3.id, 6);
        assert_eq!(node4.id, 7);
        assert_eq!(node5.id, 8);
        assert_eq!(node6.id, 9);

        lattice.ensure_nodes();
        assert_eq!(lattice.begin_nodes_at(0).len(), 2);
        assert_eq!(lattice.begin_nodes_at(1).len(), 2);
        assert_eq!(lattice.begin_nodes_at(2).len(), 2);
        assert_eq!(lattice.begin_nodes_at(5).len(), 1);
        assert_eq!(lattice.begin_nodes_at(8).len(), 1);

        assert_eq!(lattice.end_nodes_at(0).len(), 1);
        assert_eq!(lattice.end_nodes_at(1).len(), 1);
        assert_eq!(lattice.end_nodes_at(2).len(), 2);
        assert_eq!(lattice.end_nodes_at(5).len(), 2);
        assert_eq!(lattice.end_nodes_at(8).len(), 2);

        assert_eq!(
            lattice.nodes[lattice.begin_nodes_at(0)[0] as usize].id,
            node0.id
        );
        assert_eq!(
            lattice.nodes[lattice.begin_nodes_at(0)[1] as usize].id,
            node4.id
        );
        assert_eq!(
            lattice.nodes[lattice.begin_nodes_at(1)[0] as usize].id,
            node1.id
        );
        assert_eq!(
            lattice.nodes[lattice.begin_nodes_at(1)[1] as usize].id,
            node5.id
        );
        assert_eq!(
            lattice.nodes[lattice.begin_nodes_at(2)[0] as usize].id,
            node2.id
        );
        assert_eq!(
            lattice.nodes[lattice.begin_nodes_at(2)[1] as usize].id,
            node6.id
        );
        assert_eq!(
            lattice.nodes[lattice.begin_nodes_at(5)[0] as usize].id,
            node3.id
        );
        assert_eq!(
            lattice.eos_node().id,
            lattice.nodes[lattice.begin_nodes_at(8)[0] as usize].id
        );

        assert_eq!(
            lattice.bos_node().id,
            lattice.nodes[lattice.end_nodes_at(0)[0] as usize].id
        );
        assert_eq!(
            node0.id,
            lattice.nodes[lattice.end_nodes_at(1)[0] as usize].id
        );
        assert_eq!(
            node1.id,
            lattice.nodes[lattice.end_nodes_at(2)[0] as usize].id
        );
        assert_eq!(
            node4.id,
            lattice.nodes[lattice.end_nodes_at(2)[1] as usize].id
        );
        assert_eq!(
            node2.id,
            lattice.nodes[lattice.end_nodes_at(5)[0] as usize].id
        );
        assert_eq!(
            node5.id,
            lattice.nodes[lattice.end_nodes_at(5)[1] as usize].id
        );
        assert_eq!(
            node3.id,
            lattice.nodes[lattice.end_nodes_at(8)[0] as usize].id
        );
        assert_eq!(
            node6.id,
            lattice.nodes[lattice.end_nodes_at(8)[1] as usize].id
        );
    }

    #[test]
    fn test_viterbi() {
        let mut lattice = Lattice::from("ABC", 1, 2);
        assert_eq!(lattice.viterbi(), vec![]);
        // Still incomplete
        lattice.insert(0, 1, 0.0, 3);
        assert_eq!(lattice.viterbi(), vec![]);
        lattice.insert(1, 1, 0.0, 4);
        lattice.insert(2, 1, 0.0, 5);
        // XXX: In sentence piece this is not tested, still incomplete ?
        assert_eq!(lattice.viterbi().len(), 3);
    }

    #[test]
    fn test_viterbi2() {
        let mut lattice = Lattice::from("ABC", 1, 2);

        lattice.insert(0, 1, 0.0, 3);
        lattice.insert(1, 1, 0.0, 4);
        lattice.insert(2, 1, 0.0, 5);

        assert_eq!(tokens(&mut lattice), ["A", "B", "C"]);

        lattice.insert(0, 2, 2.0, 6);
        assert_eq!(tokens(&mut lattice), ["AB", "C"]);

        lattice.insert(1, 2, 5.0, 7);
        assert_eq!(tokens(&mut lattice), ["A", "BC"]);

        lattice.insert(0, 3, 10.0, 8);
        assert_eq!(tokens(&mut lattice), ["ABC"]);
    }

    #[test]
    fn viterbi_token_ids_reuse_output_buffer() {
        let mut lattice = Lattice::from("ABC", 1, 2);
        lattice.insert(0, 1, 0.0, 3);
        lattice.insert(1, 1, 0.0, 4);
        lattice.insert(2, 1, 0.0, 5);
        lattice.insert(0, 3, 10.0, 8);

        let mut token_ids = vec![99];
        lattice.viterbi_token_ids(&mut token_ids);
        assert_eq!(token_ids, [8]);

        lattice.set_sentence("A");
        lattice.viterbi_token_ids(&mut token_ids);
        assert!(token_ids.is_empty());
    }

    #[test]
    fn drops_long_path_without_recursing() {
        // Pins the default test-thread stack, so a large RUST_MIN_STACK cannot hide a regression.
        std::thread::Builder::new()
            .name("drops_long_path_without_recursing".into())
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let sentence = "0".repeat(100_000);
                let mut lattice = Lattice::from(&sentence, 1, 2);
                for pos in 0..sentence.len() {
                    lattice.insert(pos, 1, 0.0, 3);
                }
                assert_eq!(lattice.viterbi().len(), sentence.len());
            })
            .unwrap()
            .join()
            .unwrap();
    }

    fn tokens(lattice: &mut Lattice) -> Vec<String> {
        let path = lattice.viterbi();
        let mut pieces = Vec::with_capacity(path.len());
        for node in &path {
            pieces.push(lattice.piece(node));
        }
        pieces
    }

    fn nbest_tokens(lattice: &mut Lattice, n: usize) -> Vec<Vec<String>> {
        let paths = lattice.nbest(n);
        let mut tokens = Vec::with_capacity(paths.len());
        for path in &paths {
            let pieces: Vec<String> = path.iter().map(|node| lattice.piece(node)).collect();
            tokens.push(pieces);
        }
        tokens
    }

    #[test]
    fn test_nbest() {
        let mut lattice = Lattice::from("ABC", 1, 2);
        lattice.insert(0, 1, 0.0, 3);
        lattice.insert(1, 1, 0.0, 4);
        lattice.insert(2, 1, 0.0, 5);
        lattice.insert(0, 2, 2.0, 6);
        lattice.insert(1, 2, 5.0, 7);
        lattice.insert(0, 3, 10.0, 8);

        let nbests = nbest_tokens(&mut lattice, 10);
        assert_eq!(
            nbests,
            vec![
                vec!["ABC"],
                vec!["A", "BC"],
                vec!["AB", "C"],
                vec!["A", "B", "C"]
            ]
        );

        assert!(nbest_tokens(&mut lattice, 0).is_empty());
        assert_eq!(nbest_tokens(&mut lattice, 1), vec![vec!["ABC"]]);
    }
    #[test]
    fn test_log_sum_exp() {
        let mut accumulated_log_sum = 0.0;

        let values: Vec<f64> = vec![1.0, 2.0, 3.0];
        for (index, value) in values.iter().enumerate() {
            accumulated_log_sum = log_sum_exp(accumulated_log_sum, *value, index == 0);
        }
        assert_approx_eq!(
            accumulated_log_sum,
            values.iter().map(|value| value.exp()).sum::<f64>().ln(),
            0.001
        );
    }

    #[test]
    fn populate_marginal_propagates_nan_from_any_end_node() {
        // `AB` and `B` both end at position 2, so the NaN must propagate in either order.
        for nan_first in [true, false] {
            let mut lattice = Lattice::from("AB", 1, 2);
            lattice.insert(0, 1, 0.0, 1); // A
            if nan_first {
                lattice.insert(1, 1, f64::NAN, 2); // B
                lattice.insert(0, 2, 0.0, 3); // AB
            } else {
                lattice.insert(0, 2, 0.0, 3); // AB
                lattice.insert(1, 1, f64::NAN, 2); // B
            }

            let mut probs = vec![0.0; 4];
            assert!(
                lattice.populate_marginal(1.0, &mut probs).is_nan(),
                "nan_first={nan_first}"
            );
        }
    }

    #[test]
    fn marginal_backward_log_sum_propagates_expected_path_flow() {
        let mut lattice = Lattice::from("ab", 1, 2);
        lattice.insert(0, 1, 0.0, 3); // a
        lattice.insert(1, 1, 0.0, 4); // b
        lattice.insert(0, 2, 1.0, 5); // ab

        let mut expected = vec![0.0; 6];
        let log_z = lattice.populate_marginal(2.0, &mut expected);
        let direct_path = 1.0f64.exp() / (1.0f64.exp() + 1.0);
        let split_path = 1.0 / (1.0f64.exp() + 1.0);

        assert_approx_eq!(log_z, 2.0 * (1.0f64.exp() + 1.0).ln(), 0.001);
        assert_approx_eq!(expected[3], 2.0 * split_path, 0.001);
        assert_approx_eq!(expected[4], 2.0 * split_path, 0.001);
        assert_approx_eq!(expected[5], 2.0 * direct_path, 0.001);
    }

    #[test]
    fn marginal_skips_unreachable_suffix_positions() {
        // a=0, b=-inf, ab=0: partition is finite (ab path) but beta[1] is -inf.
        // Outgoing edges from pos 1 must not produce NaN (0 * exp(-inf - -inf)).
        let mut lattice = Lattice::from("ab", 1, 2);
        lattice.insert(0, 1, 0.0, 3); // a
        lattice.insert(1, 1, f64::NEG_INFINITY, 4); // b
        lattice.insert(0, 2, 0.0, 5); // ab

        let mut expected = vec![0.0; 6];
        let log_z = lattice.populate_marginal(1.0, &mut expected);

        assert_approx_eq!(log_z, 0.0, 0.001);
        assert_approx_eq!(expected[3], 0.0, 0.001);
        assert!(expected[4].is_finite());
        assert_approx_eq!(expected[4], 0.0, 0.001);
        assert_approx_eq!(expected[5], 1.0, 0.001);

        // All-negative-infinity sentence: no finite path, no NaN.
        let mut lattice = Lattice::from("ab", 1, 2);
        lattice.insert(0, 1, f64::NEG_INFINITY, 3);
        lattice.insert(1, 1, f64::NEG_INFINITY, 4);
        lattice.insert(0, 2, f64::NEG_INFINITY, 5);
        let mut expected = vec![0.0; 6];
        let log_z = lattice.populate_marginal(1.0, &mut expected);
        assert!(log_z.is_infinite() && log_z.is_sign_negative());
        assert!(expected.iter().all(|v| v.is_finite() && *v == 0.0));
    }

    #[test]
    fn empty_sentence_has_no_viterbi_path() {
        // The begin index holds EOS at position 0, but EOS is not a piece.
        let mut lattice = Lattice::from("", 1, 2);
        assert!(lattice.viterbi().is_empty());
        let mut ids = vec![99];
        lattice.viterbi_token_ids(&mut ids);
        assert!(ids.is_empty());
        assert!(lattice.nbest(0).is_empty());
        assert_eq!(lattice.nbest(2), vec![Vec::<Node>::new()]);
    }

    #[test]
    fn viterbi_without_a_complete_path_terminates_empty() {
        // No pieces at all, and a piece that does not reach the end: the
        // arena begin index holds EOS at the end position, which must never
        // be recorded as its own predecessor.
        let mut lattice = Lattice::from("ABC", 1, 2);
        assert!(lattice.viterbi().is_empty());

        lattice.insert(0, 1, 0.0, 3);
        assert!(lattice.viterbi().is_empty());
        assert!(lattice.nbest(2).is_empty());
    }

    #[test]
    fn viterbi_and_marginal_handle_negative_infinity_scores() {
        // The only path scores -inf on its first piece: still a path.
        let mut lattice = Lattice::from("AB", 1, 2);
        lattice.insert(0, 1, f64::NEG_INFINITY, 3); // A
        lattice.insert(1, 1, 0.0, 4); // B
        assert_eq!(lattice.viterbi().len(), 2);

        // A -inf end node folded before a finite one must not NaN the position.
        for neg_inf_first in [true, false] {
            let mut lattice = Lattice::from("A", 1, 2);
            if neg_inf_first {
                lattice.insert(0, 1, f64::NEG_INFINITY, 3);
                lattice.insert(0, 1, 0.0, 4);
            } else {
                lattice.insert(0, 1, 0.0, 4);
                lattice.insert(0, 1, f64::NEG_INFINITY, 3);
            }
            let mut probs = vec![0.0; 5];
            let log_z = lattice.populate_marginal(1.0, &mut probs);
            assert!(log_z.is_finite(), "neg_inf_first={neg_inf_first}");
            assert_approx_eq!(log_z, 0.0, 0.001);
            assert_approx_eq!(probs[3], 0.0, 0.001);
            assert_approx_eq!(probs[4], 1.0, 0.001);
        }
    }

    #[test]
    fn marginal_then_viterbi_on_a_reused_lattice() {
        // `populate_marginal` grows the forward buffer on its own; the
        // following Viterbi pass must size `back` for itself.
        let mut lattice = Lattice::from("ABC", 1, 2);
        lattice.insert(0, 1, 1.0, 3);
        lattice.insert(1, 1, 1.2, 4);
        lattice.insert(2, 1, 2.5, 5);
        lattice.insert(0, 3, 2.0, 6);

        let mut probs = vec![0.0; 7];
        assert!(lattice.populate_marginal(1.0, &mut probs).is_finite());
        assert_eq!(lattice.viterbi().len(), 3);
    }

    #[test]
    fn sample_multibyte() {
        // `é` is 2 bytes, so byte offset 1 is mid-character: no node starts or
        // ends there, and `sample` must skip that empty slot instead of indexing it.
        let mut lattice = Lattice::from("é", 1, 2);
        lattice.insert(0, 2, 0.0, 3);
        let sampled = lattice.sample(1.0);
        assert_eq!(sampled.len(), 1);
        assert_eq!(lattice.piece(&sampled[0]), "é");
    }

    #[test]
    fn test_populate() {
        let mut lattice = Lattice::from("ABC", 1, 2);
        lattice.insert(0, 1, 1.0, 3); // A
        lattice.insert(1, 1, 1.2, 4); // B
        lattice.insert(2, 1, 2.5, 5); // C
        lattice.insert(0, 2, 3.0, 6); // AB
        lattice.insert(1, 2, 4.0, 7); // BC
        lattice.insert(0, 3, 2.0, 8); // ABC

        let mut probs = vec![0.0; 9];
        let p1 = (1.0_f64 + 1.2 + 2.5).exp();
        let p2 = (3.0_f64 + 2.5).exp();
        let p3 = (1.0_f64 + 4.0).exp();
        let p4 = 2.0_f64.exp();
        let partition_function = p1 + p2 + p3 + p4;

        let log_z = lattice.populate_marginal(1.0, &mut probs);

        assert_approx_eq!(log_z, partition_function.ln(), 0.001);
        assert_approx_eq!(probs[0], 0.0, 0.001);
        assert_approx_eq!(probs[1], 0.0, 0.001);
        assert_approx_eq!(probs[2], 0.0, 0.001);
        assert_approx_eq!(probs[3], (p1 + p3) / partition_function, 0.001);
        assert_approx_eq!(probs[4], p1 / partition_function, 0.001);
        assert_approx_eq!(probs[5], (p1 + p2) / partition_function, 0.001);
        assert_approx_eq!(probs[6], p2 / partition_function, 0.001);
        assert_approx_eq!(probs[7], p3 / partition_function, 0.001);
        assert_approx_eq!(probs[8], p4 / partition_function, 0.001);
    }
}
