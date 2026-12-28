import unittest
import numpy as np
from compact_nano import compact_scales, expand_scales, SCALES
from doit_dt.format import (DATA, STRIDE,SCALE_ESCAPES,MAIN_SLOTS,SLOTS, PER_LAYER,SCALE_BYTES,
    descriptor,record_bytes,expert_meta,make_prefix,decode_prefix,expert_offset, HEADER)


class Compact(unittest.TestCase):
    def test_scale_roundtrip_and_rank(self):
        rng=np.random.default_rng(7821)
        values=rng.integers(119,122,(3,2,SCALES),dtype=np.uint8)
        values[0,0]=np.arange(SCALES,dtype=np.int64)%256
        values[0,1].fill(60)
        values[1,0,::32]=244
        values[2,1,31::32]=0
        buf,tail=compact_scales(values,7)
        self.assertEqual(buf.shape[-1],SCALE_BYTES)
        decoded,end=expand_scales(buf,b"padding"+tail,7)
        np.testing.assert_array_equal(decoded,values)
        self.assertEqual(end,7+len(tail))
        with self.assertRaises(ValueError):
            expand_scales(buf,b"padding"+tail[:-1],7)
        buf[2,1,-4]^=1
        with self.assertRaises(ValueError):
            expand_scales(buf,b"padding"+tail,7)

    def test_blocks_without_exceptions(self):
        values=np.full((2,SCALES),120,dtype=np.uint8)
        raw,tail=compact_scales(values)
        self.assertEqual(tail,b"")
        decoded,end=expand_scales(raw,tail)
        self.assertEqual(end,0)
        np.testing.assert_array_equal(decoded,values)

    def test_final_v2_layouts(self):
        for bits, size in ((3, 2039808), (2, 1843200), (1, 1646592)):
            self.assertEqual(record_bytes(bits, 2), size)
            meta = expert_meta(bits, 2, "0" * 64)
            self.assertEqual(meta["profile"], f"nano-q{bits}-v2")
            self.assertEqual(len(meta["codebooks_f16le"]), 2)

    def test_expert_abi(self):
        for b in (3,2,1):
            stride=record_bytes(b,2)
            self.assertLess(stride,record_bytes(b))
            self.assertEqual(stride%4096,0)
            meta=expert_meta(b,2,"0"*64)
            self.assertEqual(sum(row["nbytes"] for row in meta["components"]),stride)
            self.assertEqual(expert_offset(MAIN_SLOTS,b,2),DATA+MAIN_SLOTS*stride)
            self.assertEqual(meta["escape_offset"],DATA+MAIN_SLOTS*stride+PER_LAYER*STRIDE)
            size=meta["escape_offset"]+SCALE_ESCAPES
            table=b"".join(descriptor(i,bytes(32),b,2) for i in range(SLOTS))
            buf=make_prefix("experts",meta,size,SLOTS,bytes(32),table,b,2)
            self.assertEqual(HEADER.unpack_from(buf)[4],20+b)
            self.assertEqual(decode_prefix(buf,"experts",size,b,2)[0],meta)
            for other in (0,b):
                with self.assertRaises(ValueError):
                    decode_prefix(buf,"experts",size,other)
            with self.assertRaises(ValueError):
                decode_prefix(buf,"experts",size-1,b,2)
