//! The range decoder of RFC 6716 §4.1 (the part SILK uses). Reading past the end gives zeros, as the standard says.

/// Reads symbols from one Opus frame.
pub(super) struct RangeDecoder<'a> {
    data: &'a [u8],
    next: usize,
    last: u32,
    value: u32,
    range: u32,
}

impl<'a> RangeDecoder<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        let mut d = Self { data, next: 0, last: 0, value: 0, range: 1 << 7 };
        d.last = d.byte();
        d.value = d.range - 1 - (d.last >> 1);
        d.normalize();
        d
    }

    fn byte(&mut self) -> u32 {
        let b = self.data.get(self.next).copied().unwrap_or(0);
        self.next += 1;
        u32::from(b)
    }

    fn normalize(&mut self) {
        while self.range <= 1 << 23 {
            self.range <<= 8;
            let high = self.last;
            self.last = self.byte();
            let symbol = (high << 8 | self.last) >> 1;
            self.value = ((self.value << 8) + (255 & !symbol)) & ((1 << 31) - 1);
        }
    }

    /// A bit that is 1 with probability 1/2.
    pub(super) fn flag(&mut self) -> bool {
        let half = self.range >> 1;
        let one = self.value < half;
        if one {
            self.range = half;
        } else {
            self.value -= half;
            self.range -= half;
        }
        self.normalize();
        one
    }

    /// A symbol of an inverse cumulative table out of 256; the table ends with 0.
    pub(super) fn symbol(&mut self, table: &[u8]) -> usize {
        let unit = self.range >> 8;
        let (mut high, mut k) = (self.range, 0);
        loop {
            let low = unit * u32::from(table[k]);
            if self.value >= low {
                self.value -= low;
                self.range = high - low;
                self.normalize();
                return k;
            }
            high = low;
            k += 1;
        }
    }
}
