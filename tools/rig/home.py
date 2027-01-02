# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""导入它以后，就能用 mrelay 里不依赖插件的那几个包，不用装整个插件。"""

import os
import sys
import types

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "mrelay")
for name in ("", "asset", "character"):  # fitting is plain numpy and loads as it is
    module = types.ModuleType("mrelay" + (f".{name}" if name else ""))
    module.__path__ = [os.path.join(SRC, name)]
    sys.modules.setdefault(module.__name__, module)
