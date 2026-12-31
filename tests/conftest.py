import os
import tempfile

# Never read or write the developer's own settings
os.environ["BAG_CONFIG"] = os.path.join(tempfile.mkdtemp(prefix="bag-test-"), "config.json")
