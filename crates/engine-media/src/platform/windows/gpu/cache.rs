//! Idle surfaces and published planes share one per-device budget. Moving
//! ownership into or out of this list never calls COM under the list lock.
use super::{
    Key, Pair,
    pool::{Layout, Reference},
};
use std::{
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

const LIMIT: u64 = 512_000_000;
const TTL: Duration = Duration::from_secs(10);

enum Idle {
    Pool(Reference),
    Pair(Pair),
}

impl Idle {
    fn bytes(&self) -> u64 {
        match self {
            Self::Pair(p) => p.key.bytes(),
            Self::Pool(p) => p.bytes(),
        }
    }

    fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Pair(a), Self::Pair(b)) => a.key == b.key,
            (Self::Pool(a), Self::Pool(b)) => a.layout.same_format(b.layout),
            _ => false,
        }
    }
}

#[derive(Default)]
struct List {
    items: Vec<(Instant, Idle)>,
    closed: bool,
}

#[derive(Default)]
pub(super) struct Cache {
    list: Mutex<List>,
    wake: Condvar,
}

impl Cache {
    pub fn new() -> std::io::Result<Arc<Self>> {
        let cache = Arc::new(Self::default());
        let worker = cache.clone();
        std::thread::Builder::new()
            .name("D3D11 idle surfaces".into())
            .spawn(move || worker.expire())?;
        Ok(cache)
    }

    // A decoder need not reopen for a large idle pool to be released.
    fn expire(&self) {
        let mut list = self.list.lock().unwrap();
        while !list.closed {
            let Some((oldest, _)) = list.items.first() else {
                list = self.wake.wait(list).unwrap();
                continue;
            };
            if let Some(wait) = TTL.checked_sub(oldest.elapsed()) {
                list = self.wake.wait_timeout(list, wait).unwrap().0;
            } else {
                let item = list.items.remove(0);
                drop(list);
                drop(item);
                list = self.list.lock().unwrap();
            }
        }
    }

    pub fn drain(&self, close: bool) -> u64 {
        let items = {
            let mut list = self.list.lock().unwrap();
            list.closed |= close;
            self.wake.notify_one();
            std::mem::take(&mut list.items)
        };
        items.iter().map(|(_, e)| e.bytes()).sum()
    }

    // Never destroy objects belonging to a hung driver.
    pub fn abandon(&self) {
        self.list.lock().unwrap().closed = true;
        self.wake.notify_one();
    }

    fn put(&self, value: Idle) {
        let mut list = self.list.lock().unwrap();
        let max = match value {
            Idle::Pool(_) => 1,
            Idle::Pair(_) => 4,
        };
        if !list.closed
            && list.items.iter().filter(|(_, e)| value.matches(e)).count() < max
            && value.bytes() + list.items.iter().map(|(_, e)| e.bytes()).sum::<u64>() <= LIMIT
        {
            list.items.push((Instant::now(), value));
            self.wake.notify_one();
        }
    }

    fn take(&self, matches: impl Fn(&Idle) -> bool) -> Option<Idle> {
        let mut list = self.list.lock().unwrap();
        if list.closed {
            return None;
        }
        let i = list
            .items
            .iter()
            .position(|(at, v)| at.elapsed() < TTL && matches(v))?;
        Some(list.items.remove(i).1)
    }

    pub fn put_pool(&self, r: Reference) {
        self.put(Idle::Pool(r));
    }
    pub fn put_pair(&self, p: Pair) {
        self.put(Idle::Pair(p));
    }
    pub fn take_pool(&self, layout: Layout) -> Option<Reference> {
        match self.take(|v| matches!(v, Idle::Pool(p) if p.layout == layout))? {
            Idle::Pool(p) => Some(p),
            _ => unreachable!(),
        }
    }
    pub fn take_pair(&self, key: Key) -> Option<Pair> {
        match self.take(|v| matches!(v, Idle::Pair(p) if p.key == key))? {
            Idle::Pair(p) => Some(p),
            _ => unreachable!(),
        }
    }
}
