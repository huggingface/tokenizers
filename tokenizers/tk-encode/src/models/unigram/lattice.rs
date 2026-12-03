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

struct Hypothesis {
    node_id: usize,
    next: Option<HypothesisRef>,
    fx: f64,
    gx: f64,
}
impl Hypothesis {
    pub fn new(node_id: usize, next: Option<HypothesisRef>, fx: f64, gx: f64) -> Self {
        Self {
            node_id,
            next,
            fx,
            gx,
        }
    }
}
impl PartialEq for Hypothesis {
    fn eq(&self, other: &Self) -> bool {
        self.fx == other.fx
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
        if self.fx < other.fx {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    }
}

/// Structure to implement Viterbi algorithm to find the best encoding, or sample
/// from all possible encodings of a given sentence.
#[derive(Debug)]
pub struct Lattice<'a> {
    pub(super) sentence: &'a str,
    len: usize,
    pub(super) nodes: Vec<Node>,
    begin_nodes_data: Vec<u32>,
    begin_nodes_off: Vec<u32>,
    end_nodes_data: Vec<u32>,
    end_nodes_off: Vec<u32>,
    begin_fill: Vec<u32>,
    end_fill: Vec<u32>,
    /// Viterbi-only state, kept out of [`Node`] so the E-step touches 24 bytes per node.
    prev: Vec<u32>,
    backtrace_score: Vec<f64>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    _bos_id: usize,
    _eos_id: usize,
}

impl std::fmt::Display for Lattice<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let slots = self.len + 1;
        let mut begin: Vec<Vec<String>> = vec![vec![]; slots];
        let mut end: Vec<Vec<String>> = vec![vec![]; slots];
        for (i, node) in self.nodes.iter().enumerate() {
            if i != 0 {
                begin[node.pos as usize].push(self.piece(node));
            }
            if i != 1 {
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

/// A node from the lattice, that helps reconstruct the underlying `String`
#[derive(Debug, Clone)]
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

/// Returns log(exp(x) + exp(y)).
/// if init_mode is true, returns log(exp(y)) == y.
/// log(\sum_i exp(a[i])) can be computed as
/// for (int i = 0; i < a.size(); ++i)
///   x = LogSumExp(x, a[i], i == 0);
#[inline]
fn log_sum_exp(x: f64, y: f64, init_mode: bool) -> f64 {
    if init_mode {
        y
    } else {
        let (vmin, vmax) = if x > y { (y, x) } else { (x, y) };
        let k_minus_log_epsilon = 50.0;
        if vmax > vmin + k_minus_log_epsilon {
            vmax
        } else {
            vmax + ((vmin - vmax).exp() + 1.0).ln()
        }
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
            begin_nodes_data: Vec::new(),
            begin_nodes_off: Vec::new(),
            end_nodes_data: Vec::new(),
            end_nodes_off: Vec::new(),
            begin_fill: Vec::new(),
            end_fill: Vec::new(),
            prev: Vec::new(),
            backtrace_score: Vec::new(),
            alpha: Vec::new(),
            beta: Vec::new(),
            _bos_id: bos_id,
            _eos_id: eos_id,
        };
        lattice.set_sentence(sentence);
        lattice
    }

    pub fn set_sentence(&mut self, sentence: &'a str) {
        self.nodes.clear();
        self.begin_nodes_off.clear();
        self.end_nodes_off.clear();

        self.sentence = sentence;
        self.len = sentence.len();
        self.nodes.push(Node::new(self._bos_id, 0, 0, 0.0));
        self.nodes
            .push(Node::new(self._eos_id, self.len as u32, 0, 0.0));
    }

    #[inline]
    pub(crate) fn insert(&mut self, pos: usize, length: usize, score: f64, id: usize) {
        self.nodes
            .push(Node::new(id, pos as u32, length as u32, score));
        if !self.begin_nodes_off.is_empty() {
            self.begin_nodes_off.clear();
            self.end_nodes_off.clear();
        }
    }

    pub(super) fn ensure_nodes(&mut self) {
        let slots = self.len + 1;
        if self.begin_nodes_off.len() == slots + 1 && self.end_nodes_off.len() == slots + 1 {
            return;
        }

        self.begin_nodes_off.clear();
        self.begin_nodes_off.resize(slots + 1, 0);
        self.end_nodes_off.clear();
        self.end_nodes_off.resize(slots + 1, 0);

        for (i, node) in self.nodes.iter().enumerate() {
            if i != 0 {
                self.begin_nodes_off[node.pos as usize + 1] += 1;
            }
            if i != 1 {
                self.end_nodes_off[node.pos as usize + node.length as usize + 1] += 1;
            }
        }
        for i in 0..slots {
            self.begin_nodes_off[i + 1] += self.begin_nodes_off[i];
            self.end_nodes_off[i + 1] += self.end_nodes_off[i];
        }

        let btotal = self.begin_nodes_off[slots] as usize;
        let etotal = self.end_nodes_off[slots] as usize;
        self.begin_nodes_data.resize(btotal, 0);
        self.end_nodes_data.resize(etotal, 0);

        self.begin_fill.clear();
        self.begin_fill
            .extend_from_slice(&self.begin_nodes_off[..slots]);
        self.end_fill.clear();
        self.end_fill
            .extend_from_slice(&self.end_nodes_off[..slots]);

        for (i, node) in self.nodes.iter().enumerate() {
            let idx = i as u32;
            if i != 0 {
                let p = node.pos as usize;
                let dst = self.begin_fill[p] as usize;
                self.begin_nodes_data[dst] = idx;
                self.begin_fill[p] += 1;
            }
            if i != 1 {
                let p = node.pos as usize + node.length as usize;
                let dst = self.end_fill[p] as usize;
                self.end_nodes_data[dst] = idx;
                self.end_fill[p] += 1;
            }
        }
    }

    #[inline]
    pub(super) fn begin_nodes_at(&self, pos: usize) -> &[u32] {
        let start = self.begin_nodes_off[pos] as usize;
        let end = self.begin_nodes_off[pos + 1] as usize;
        &self.begin_nodes_data[start..end]
    }

    #[inline]
    pub(super) fn end_nodes_at(&self, pos: usize) -> &[u32] {
        let start = self.end_nodes_off[pos] as usize;
        let end = self.end_nodes_off[pos + 1] as usize;
        &self.end_nodes_data[start..end]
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

    fn viterbi_indices_into(&mut self, results: &mut Vec<usize>) {
        results.clear();
        if !self.populate_viterbi_backtrace() {
            return;
        }
        let root_id = self.begin_nodes_at(self.len)[0] as usize;
        let mut node_id = self.prev[root_id];
        while node_id != u32::MAX {
            let prev = self.prev[node_id as usize];
            if prev == u32::MAX {
                break;
            }
            results.push(node_id as usize);
            node_id = prev;
        }
        results.reverse();
    }

    fn populate_viterbi_backtrace(&mut self) -> bool {
        self.ensure_nodes();
        let len = self.len;
        let node_count = self.nodes.len();
        if self.prev.len() < node_count {
            self.prev.resize(node_count, u32::MAX);
            self.backtrace_score.resize(node_count, 0.0);
        }
        let mut pos = 0;
        while pos <= len {
            let bs = self.begin_nodes_off[pos] as usize;
            let be = self.begin_nodes_off[pos + 1] as usize;
            if bs == be {
                return false;
            }
            let ending_nodes_start = self.end_nodes_off[pos] as usize;
            let ending_nodes_end = self.end_nodes_off[pos + 1] as usize;
            for bi in bs..be {
                let beginning_node_id = self.begin_nodes_data[bi] as usize;
                self.prev[beginning_node_id] = u32::MAX;
                let mut best_score = 0.0;
                let mut best_node: Option<u32> = None;
                let beginning_node_score = self.nodes[beginning_node_id].score;
                for ei in ending_nodes_start..ending_nodes_end {
                    let ending_node_id = self.end_nodes_data[ei] as usize;
                    let score = self.backtrace_score[ending_node_id] + beginning_node_score;
                    if best_node.is_none() || score > best_score {
                        best_node = Some(ending_node_id as u32);
                        best_score = score;
                    }
                }
                match best_node {
                    Some(bnode) => {
                        self.prev[beginning_node_id] = bnode;
                        self.backtrace_score[beginning_node_id] = best_score;
                    }
                    None => return false,
                }
            }
            if pos < self.len {
                pos += utf8_char_width(self.sentence.as_bytes()[pos]);
            } else {
                break;
            }
        }

        let root_id = self.begin_nodes_data[self.begin_nodes_off[len] as usize] as usize;
        self.prev[root_id] != u32::MAX
    }

    pub(crate) fn piece(&self, node: &Node) -> String {
        self.sentence[node.start()..node.end()].to_owned()
    }

    pub fn nbest(&mut self, n: usize) -> Vec<Vec<Node>> {
        match n {
            0 => vec![],
            1 => vec![self.viterbi()],
            _ => {
                self.ensure_nodes();
                let mut agenda: Agenda = QuaternaryHeap::new();
                let mut hypotheses: Vec<Vec<Node>> = vec![];
                let eos_id = self.begin_nodes_at(self.len)[0] as usize;
                let score = self.nodes[eos_id].score;
                let hypo = Hypothesis::new(eos_id, None, score, score);
                agenda.push(hypo);

                self.populate_viterbi_backtrace();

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
                        let ending_nodes_start = self.end_nodes_off[end_pos] as usize;
                        let ending_nodes_end = self.end_nodes_off[end_pos + 1] as usize;
                        for ei in ending_nodes_start..ending_nodes_end {
                            let ending_node_id = self.end_nodes_data[ei] as usize;
                            let fx = self.backtrace_score[ending_node_id] + top.gx;
                            let gx = self.nodes[ending_node_id].score + top.gx;
                            let hyp =
                                Hypothesis::new(ending_node_id, Some(Rc::clone(&top)), fx, gx);
                            agenda.push(hyp);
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
    pub(crate) fn eos_node(&self) -> &Node {
        &self.nodes[1]
    }

    pub fn populate_marginal(&mut self, freq: f64, expected: &mut [f64]) -> f64 {
        self.ensure_nodes();
        let len = self.len();
        let n_positions = len + 1;
        if self.alpha.len() < n_positions {
            self.alpha.resize(n_positions, 0.0);
        }
        if self.beta.len() < n_positions {
            self.beta.resize(n_positions, 0.0);
        }

        self.alpha[0] = 0.0;
        self.beta[len] = 0.0;

        for pos in 0..=len {
            let ending_nodes_start = self.end_nodes_off[pos] as usize;
            let ending_nodes_end = self.end_nodes_off[pos + 1] as usize;
            if ending_nodes_start == ending_nodes_end {
                self.alpha[pos] = 0.0;
            } else {
                let first = self.end_nodes_data[ending_nodes_start] as usize;
                let node = &self.nodes[first];
                let mut alpha = node.score + self.alpha[node.pos as usize];
                for ending_node_index in (ending_nodes_start + 1)..ending_nodes_end {
                    let ending_node_id = self.end_nodes_data[ending_node_index] as usize;
                    let node = &self.nodes[ending_node_id];
                    let y = node.score + self.alpha[node.pos as usize];
                    let (vmin, vmax) = if alpha > y { (y, alpha) } else { (alpha, y) };
                    alpha = if vmax > vmin + 50.0 {
                        vmax
                    } else {
                        vmax + ((vmin - vmax).exp() + 1.0).ln()
                    };
                }
                self.alpha[pos] = alpha;
            }
        }
        let z = self.alpha[len];
        for pos in (0..=len).rev() {
            let bs = self.begin_nodes_off[pos] as usize;
            let be = self.begin_nodes_off[pos + 1] as usize;
            if bs == be {
                self.beta[pos] = 0.0;
            } else {
                let first = self.begin_nodes_data[bs] as usize;
                let node = &self.nodes[first];
                let mut beta = node.score + self.beta[node.end()];
                if pos < len {
                    let a = self.alpha[pos];
                    let total = a + node.score + self.beta[node.end()] - z;
                    expected[node.id] += freq * total.exp();
                }
                for bi in (bs + 1)..be {
                    let beginning_node_id = self.begin_nodes_data[bi] as usize;
                    let node = &self.nodes[beginning_node_id];
                    let y = node.score + self.beta[node.end()];
                    let (vmin, vmax) = if beta > y { (y, beta) } else { (beta, y) };
                    beta = if vmax > vmin + 50.0 {
                        vmax
                    } else {
                        vmax + ((vmin - vmax).exp() + 1.0).ln()
                    };
                    if pos < len {
                        let a = self.alpha[pos];
                        let total = a + node.score + self.beta[node.end()] - z;
                        expected[node.id] += freq * total.exp();
                    }
                }
                self.beta[pos] = beta;
            }
        }
        freq * z
    }

    pub(crate) fn sample(&mut self, theta: f64) -> Vec<Node> {
        self.ensure_nodes();
        let len = self.len();
        if len == 0 {
            return vec![];
        }
        let mut alpha = vec![0.0; self.nodes.len()];
        for pos in 0..=len {
            let ending_nodes_start = self.end_nodes_off[pos] as usize;
            let ending_nodes_end = self.end_nodes_off[pos + 1] as usize;
            let first_end = self.end_nodes_data[ending_nodes_start] as usize;
            let bs = self.begin_nodes_off[pos] as usize;
            let be = self.begin_nodes_off[pos + 1] as usize;
            for bi in bs..be {
                let beginning_node_id = self.begin_nodes_data[bi] as usize;
                for ei in ending_nodes_start..ending_nodes_end {
                    let ending_node_id = self.end_nodes_data[ei] as usize;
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
        let eos_id = self.begin_nodes_data[self.begin_nodes_off[len] as usize] as usize;
        let mut z = alpha[eos_id];
        let mut node_id = eos_id;
        loop {
            probs.clear();
            let pos = self.nodes[node_id].pos as usize;
            let ending_nodes_start = self.end_nodes_off[pos] as usize;
            let ending_nodes_end = self.end_nodes_off[pos + 1] as usize;
            for ei in ending_nodes_start..ending_nodes_end {
                let ending_node_id = self.end_nodes_data[ei] as usize;
                probs.push(
                    (alpha[ending_node_id] + theta * self.nodes[ending_node_id].score - z).exp(),
                )
            }
            let dist = WeightedIndex::new(&probs).unwrap();
            let choice = dist.sample(&mut rng);
            node_id = self.end_nodes_data[ending_nodes_start + choice] as usize;
            if node_id == 0 {
                break;
            }
            z = alpha[node_id];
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
        for p in &nbest_paths {
            let path_score: f64 = p.iter().map(|node| node.score).sum();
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
        assert_eq!(lattice.begin_nodes_off.len() - 1, 2);
        assert_eq!(lattice.end_nodes_off.len() - 1, 2);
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
        let mut x = 0.0;

        let v: Vec<f64> = vec![1.0, 2.0, 3.0];
        for (i, y) in v.iter().enumerate() {
            x = log_sum_exp(x, *y, i == 0);
        }
        assert_approx_eq!(x, v.iter().map(|n| n.exp()).sum::<f64>().ln(), 0.001);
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
        let z = p1 + p2 + p3 + p4;

        let log_z = lattice.populate_marginal(1.0, &mut probs);

        assert_approx_eq!(log_z, z.ln(), 0.001);
        assert_approx_eq!(probs[0], 0.0, 0.001);
        assert_approx_eq!(probs[1], 0.0, 0.001);
        assert_approx_eq!(probs[2], 0.0, 0.001);
        assert_approx_eq!(probs[3], (p1 + p3) / z, 0.001);
        assert_approx_eq!(probs[4], (p1) / z, 0.001);
        assert_approx_eq!(probs[5], (p1 + p2) / z, 0.001);
        assert_approx_eq!(probs[6], (p2) / z, 0.001);
        assert_approx_eq!(probs[7], (p3) / z, 0.001);
        assert_approx_eq!(probs[8], (p4) / z, 0.001);
    }
}
