import bench.support.FP.Rounded.Core
import bench.support.FP.Rounded.Pair
import bench.support.FP.Rounded.Roundings

/-! The rounded-real model, in three parts:

- `Core`: extended values, the rounding interface, accumulation plans, the
  algebra the kernels run on, and the rules of the table as properties of a
  rounding;
- `Pair`: kernel launches, their serializations, and the statements
  `Pair.Equivalent` and `Pair.Inequivalent`;
- `Roundings`: concrete roundings that admit the table. -/
