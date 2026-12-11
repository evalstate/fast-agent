"""Baked Fraunces-900 "fast-agent" lettering for the atomic splash (scripts/bake_splash_glyphs.py)."""

from __future__ import annotations

# 'fast-agent' px=16 rotate=0.0 (75x15 dots)
WORDMARK_16 = (
    75,
    (
        "3c00000000000000000",
        "6e00000000000000000",
        "ee00004000007000018",
        "700000c00000f000038",
        "fcf8fff01f8fc7cef7e",
        "fdddcdf03b9dcfdff7c",
        "799df9c7fbfdfdee738",
        "78fdf9c7cfddffce778",
        "79fcfdc01fdfde0e778",
        "7bdf9df83bcf1fee73e",
        "fffffdf03fffcfdf7be",
        "00ccf0401cdfe300018",
        "000000000019e000000",
        "00000000003ce000000",
        "00000000001fc000000",
    ),
)

# 'fast-agent' px=20 rotate=0.0 (88x19 dots)
WORDMARK_20 = (
    88,
    (
        "3e00000000000000000000",
        "7f00000000000000000000",
        "f700000000000030000000",
        "f700000e00000078000018",
        "7800000e000000f8000038",
        "fe7f1fff807f0fd3f1deff",
        "ffff39ff80ff3fe7ffffff",
        "7ce7bcde1ee7bdee7fff78",
        "78e7bf9e7fe7bdff7bcf78",
        "783fbfde7e3fbcfffbcf78",
        "78ff9ffe00ffbfef03cf78",
        "78e7b3ff80e78f8ffbcf7f",
        "7ffffbdf81ffde07fbcf7f",
        "ffffff9f00ffbfe3f7ffbe",
        "0000000000001ff0000000",
        "0000000000001ff0000000",
        "00000000000038f0000000",
        "0000000000003fe0000000",
        "0000000000001fc0000000",
    ),
)

# 'fast-agent' px=26 rotate=0.0 (108x25 dots)
WORDMARK_26 = (
    108,
    (
        "1f0000000000000000000000000",
        "3fc000000000000000000000000",
        "7bc000000000000000000000000",
        "7bc000000000000000000000000",
        "79c000001c00000001e00000030",
        "7c0000001c00000003e00000070",
        "3e0000003c00000007e000000f8",
        "ffcff1ffff801fe1fecfe1ef9ff",
        "fffff3ffff807ff3ff1ff7fffff",
        "3f3cfbc77c007df7cfbeffffdf8",
        "3e3cfbf37c3ffdf7cfbcffe7cf0",
        "3e38fbfe7c7fb1f7cffcfbe7cf0",
        "3e0ffbff7c7f1ff7effffbe7cf0",
        "3e3ff9ff7c7f3ff3efbe03e7cf0",
        "3e3cf97f7c807df3ff3e1be7cf9",
        "3e7cff8f7f807df8fc3ffbe7cff",
        "7fffffcf7f807ffde01fffe7eff",
        "fffffffe3f007ffbff1ff7ffefe",
        "7f9e3bfc1e003c73ffc7c3e7c38",
        "0000000000000003ffc00000000",
        "0000000000000001ffc00000000",
        "000000000000000787c00000000",
        "0000000000000007c3c00000000",
        "0000000000000007ff800000000",
        "0000000000000003fe000000000",
    ),
)

# 'fast-agent' px=32 rotate=0.0 (132x31 dots)
WORDMARK_32 = (
    132,
    (
        "0fc000000000000000000000000000000",
        "3ff000000000000000000000000000000",
        "7df000000000000000000000000000000",
        "7cf800000000000000000000000000000",
        "7cf800000008000000000080000000020",
        "7cf00000001c0000000003e00000000f0",
        "7e600000003c0000000007e00000000f0",
        "3f000000007c0000000007e00000001f0",
        "7fe0fc03e5ff8000fc006fe1f00c3c7fe",
        "fff3ff0fffffc003ff07fecffc3efefff",
        "ffffff9fffffc007ff8fff1ffefffffff",
        "3fcf9f9f1fff000fdf9f3f9f7fffff7fc",
        "3f0f9fbf8efc000fdf9f1fbe3fffff3f0",
        "3f8f9fbfe4fc1fef9fbf1ffe3f7e3f3f0",
        "3f821f9ffcfc3fe21fbf9fffff7e3f3f0",
        "3f83ff9ffefc3fe1ffbf9ffffe7e3f3f0",
        "3f87ff8ffffc3fe7ff9fdffffc7e3f3f0",
        "3f8f9f87fffc000fdf9fff3f027e3f3f0",
        "3f1f9f99fffcc01f9f87fe3f8f7e3f3f3",
        "3f9fdffc3fffc01fdfe3f83ffe7e3f3ff",
        "7ffffffe3effc01fffe7c01ffefe7fbfe",
        "fffffffffe7f800fffeffe0ffcff7fbfe",
        "7fe7e7dffc3f0007e7cfff87f8ff7f9f8",
        "00000008e0000000000fffc0000000000",
        "0000000000000000000fffc0000000000",
        "0000000000000000000fffe0000000000",
        "0000000000000000001e1fc0000000000",
        "0000000000000000003e07c0000000000",
        "0000000000000000003fffc0000000000",
        "0000000000000000001fff80000000000",
        "0000000000000000000ffc00000000000",
    ),
)

# Largest first: (width_dots, packed_rows).
WORDMARKS: tuple[tuple[int, tuple[str, ...]], ...] = (
    WORDMARK_32,
    WORDMARK_26,
    WORDMARK_20,
    WORDMARK_16,
)
