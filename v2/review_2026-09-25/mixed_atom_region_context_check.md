# Does the existing regional-context model split atom 1109's meanings?

25 September 2026, post-hoc diagnostic on the 24 atom-1109 cases of
the prospective independent source-balanced challenge. The persisted,
reload-checked PCA-64/K-means-128 ViT-L regional-context model was
fitted **without these photo verdicts** on the earlier frozen
4,096-photo sample. Join its training assignments by exact original
global row and 8×8 region, then sum atom 1109's positive response by
context ID within each selected photograph. This asks whether the
existing coactivation context can disambiguate road and bonnet. It
does not fit a classifier or set a mask.

It cannot safely do so at this resolution. Context **2** holds **100%**
of atom 1109's response in the visibly exterior Google path/road
photographs **988989 and 987001**, but also **100%** in Apple bonnet
photo **6954378**, Mapillary pano bonnet photo **3088732**, and all
three selected Mapillary pano CH views **5545875/5549984/5546166**.
Apple bonnet 6957406 is 70% context 2, and pano bonnet 3176486 is
75% context 2. Other source-specific contexts occur on Mapillary
expansion and sequence views, but a context-2 exclusion would delete
real exterior road/path cells. Context ID itself has no universal
meaning outside this exact fitted generation. The model's original
training sample contains these rows, though its fit never used their
visual verdicts; this remains a diagnostic, not independent
performance validation.

The finding rules out another simple global filter (atom 1109 plus
K=128 context 2). Additional pixel-level evidence may help distinguish
ego-vehicle foreground from the same road texture; it must be checked
against source and place variation and must preserve the road cells.
