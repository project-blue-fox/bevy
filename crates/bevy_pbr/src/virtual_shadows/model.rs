//! A CPU model of the page management in `management.wesl`, for tests: the same rules, run in order
//! on one thread. The shaders hand out pages in atomic order within a bucket; the model in index
//! order, so tests check what the rules guarantee, not which slot a page lands in.

use bevy_platform::collections::HashMap;

const NO_ENTRY: u32 = u32::MAX;

/// One frame's input: which page-table entries pixels request, which mapped entries are dirty.
pub(super) struct Frame<'a> {
    pub requested: &'a [u32],
    pub dirty: &'a [u32],
}

/// What the frame did.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Outcome {
    pub rendered: Vec<u32>,
    pub cached: u32,
    pub overflow: u32,
}

pub(super) struct Model {
    /// Entry to physical page.
    pub mapped: HashMap<u32, u32>,
    /// Physical page to (owner entry, last requested frame).
    pub pages: Vec<(u32, u32)>,
    pub frame: u32,
}

impl Model {
    pub fn new(pool_pages: u32) -> Self {
        Self {
            mapped: HashMap::default(),
            pages: vec![(NO_ENTRY, 0); pool_pages as usize],
            frame: 1,
        }
    }

    fn bucket(&self, page: u32) -> Option<u32> {
        let (owner, last) = self.pages[page as usize];
        if owner == NO_ENTRY {
            return Some(0);
        }
        match self.frame - last {
            0 => None,
            age if age >= 64 => Some(1),
            age if age >= 16 => Some(2),
            age if age >= 4 => Some(3),
            _ => Some(4),
        }
    }

    pub fn run(&mut self, frame: &Frame) -> Outcome {
        let mut out = Outcome::default();
        let mut new_requests = Vec::new();
        let mut requested: Vec<u32> = frame.requested.to_vec();
        requested.sort_unstable();
        requested.dedup();
        // collect_requests
        for &e in &requested {
            if let Some(&p) = self.mapped.get(&e) {
                self.pages[p as usize].1 = self.frame;
                if frame.dirty.contains(&e) {
                    out.rendered.push(e);
                } else {
                    out.cached += 1;
                }
            } else {
                new_requests.push(e);
            }
        }
        // classify, prefix, scatter
        let mut available: Vec<u32> = Vec::new();
        for b in 0..5 {
            available.extend((0..self.pages.len() as u32).filter(|&p| self.bucket(p) == Some(b)));
        }
        // allocate
        for (i, &e) in new_requests.iter().enumerate() {
            let Some(&p) = available.get(i) else {
                out.overflow += 1;
                continue;
            };
            let old = self.pages[p as usize].0;
            if old != NO_ENTRY {
                self.mapped.remove(&old);
            }
            self.mapped.insert(e, p);
            self.pages[p as usize] = (e, self.frame);
            out.rendered.push(e);
        }
        self.frame += 1;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_still_view_renders_its_pages_once_then_reads_the_cache() {
        let mut m = Model::new(16);
        let requested = [3, 7, 9];
        let first = m.run(&Frame {
            requested: &requested,
            dirty: &[],
        });
        assert_eq!(first.rendered.len(), 3);
        for _ in 0..10 {
            let next = m.run(&Frame {
                requested: &requested,
                dirty: &[],
            });
            assert!(next.rendered.is_empty());
            assert_eq!(next.cached, 3);
        }
    }

    #[test]
    fn a_dirty_page_is_rendered_again_only_when_requested() {
        let mut m = Model::new(16);
        m.run(&Frame {
            requested: &[1, 2],
            dirty: &[],
        });
        let out = m.run(&Frame {
            requested: &[1],
            dirty: &[1, 2],
        });
        assert_eq!(out.rendered, vec![1]);
    }

    #[test]
    fn eviction_takes_free_pages_first_then_the_least_recently_requested() {
        let mut m = Model::new(4);
        // Frame 1: four pages fill the pool.
        m.run(&Frame {
            requested: &[10, 11, 12, 13],
            dirty: &[],
        });
        // Frames 2..=20: only 12 and 13 stay requested; 10 and 11 age.
        for _ in 0..19 {
            m.run(&Frame {
                requested: &[12, 13],
                dirty: &[],
            });
        }
        // 11 requested once more, so 10 is the oldest.
        m.run(&Frame {
            requested: &[11, 12, 13],
            dirty: &[],
        });
        let out = m.run(&Frame {
            requested: &[11, 12, 13, 20],
            dirty: &[],
        });
        assert_eq!(out.rendered, vec![20]);
        assert!(!m.mapped.contains_key(&10), "the oldest page is evicted");
        assert!(m.mapped.contains_key(&11));
    }

    #[test]
    fn requests_beyond_the_pool_overflow_and_never_evict_pages_in_use() {
        let mut m = Model::new(2);
        let out = m.run(&Frame {
            requested: &[1, 2, 3],
            dirty: &[],
        });
        assert_eq!(out.overflow, 1);
        assert_eq!(m.mapped.len(), 2);
        let again = m.run(&Frame {
            requested: &[1, 2, 3],
            dirty: &[],
        });
        // The two mapped pages are in use this frame: the third still has no page.
        assert_eq!(again.overflow, 1);
        assert_eq!(again.cached, 2);
    }
}
