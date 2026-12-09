import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.RotaryAngle
open VeriTile Triton
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 6000

def taylor (x : ℝ) : ℂ := ∑ k ∈ Finset.range 16, ((x : ℂ) * Complex.I)^k / k.factorial

theorem taylor_bound (x : ℝ) (nonneg : 0 ≤ x) (small : x ≤ 5/4) :
    ‖Complex.exp ((x : ℂ) * Complex.I)-taylor x‖ ≤ x^16 / 20922789888000 * 2 := by
  have magnitude : ‖(x : ℂ)*Complex.I‖=x := by
    rw [norm_mul,Complex.norm_I,mul_one,Complex.norm_real,Real.norm_eq_abs,abs_of_nonneg nonneg]
  have ratio : ‖(x : ℂ)*Complex.I‖ / ((16+1 : Nat) : ℝ) ≤ 1/2 := by
    rw [magnitude]
    norm_num
    linarith
  have bound := Complex.exp_bound' (x:=(x : ℂ)*Complex.I) (n:=16) ratio
  rw [magnitude] at bound
  norm_num [Nat.factorial,taylor] at bound ⊢
  exact bound

theorem power_10000_half : (10000 : ℝ)^(-(1/2 : ℝ)) = 1/100 := by
  rw [Real.rpow_neg (by norm_num), ← Real.sqrt_eq_rpow,
    show (10000 : ℝ) = 100^2 by norm_num, Real.sqrt_sq (by norm_num)]
  norm_num

theorem power_1000000_half : (1000000 : ℝ)^(-(1/2 : ℝ)) = 1/1000 := by
  rw [Real.rpow_neg (by norm_num), ← Real.sqrt_eq_rpow,
    show (1000000 : ℝ) = 1000^2 by norm_num, Real.sqrt_sq (by norm_num)]
  norm_num

theorem power_10000_quarter : (10000 : ℝ)^(-(1/4 : ℝ)) = 1/10 := by
  rw [Real.rpow_neg (by norm_num), show (1/4 : ℝ) = (1/2)*(1/2) by norm_num,
    Real.rpow_mul (by norm_num), ← Real.sqrt_eq_rpow, ← Real.sqrt_eq_rpow,
    show (10000 : ℝ) = 100^2 by norm_num, Real.sqrt_sq (by norm_num),
    show (100 : ℝ) = 10^2 by norm_num, Real.sqrt_sq (by norm_num)]
  norm_num

#axiomsClean taylor_bound
#axiomsClean power_10000_half
#axiomsClean power_1000000_half
#axiomsClean power_10000_quarter

def thetaLeftPhase := FP.Value.ofBits .fp32 0x3c23d70a
theorem thetaLeft_phase_word : thetaLeftPhase.toRat? = some (5368709/536870912) := by decide +kernel

def thetaLeftCos := FP.Value.ofBits .fp32 0x3f7ffcb9
theorem thetaLeft_cos_word : thetaLeftCos.toRat? = some (16776377/16777216) := by decide +kernel

theorem thetaLeft_cos_midpoints :
    |Real.cos (5368709/536870912) - ((16776377/16777216) : ℝ)| < (1/33554432) := by
  have projection : (taylor (5368709/536870912)).re = (14406712071087046762124800730626025308746150430742347783929236755454594049130003072100835279050085313949564006378256263828664466868503/14407432436673601019955521880354653213271865370725946833372042091040332993841389630053062320702894786883563575119607004262591941836800) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_re_le_norm (Complex.exp ((((5368709/536870912) : ℝ) : ℂ) * Complex.I) -
    taylor (5368709/536870912))).trans (taylor_bound (5368709/536870912) (by norm_num) (by norm_num))
  rw [Complex.sub_re,Complex.exp_ofReal_mul_I_re,projection] at bound
  have rationalBound :
      |Real.cos (5368709/536870912) - (14406712071087046762124800730626025308746150430742347783929236755454594049130003072100835279050085313949564006378256263828664466868503/14407432436673601019955521880354653213271865370725946833372042091040332993841389630053062320702894786883563575119607004262591941836800)| ≤ (476340856001571482622412825527131308608120851481882480248735050917643853711211545694692905047191743833032641/498319160472336589534282217321817568309166606823167722831784757591663757974389413232293623936779141511169544573189079207253327840978110251184898965504000) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean thetaLeft_cos_midpoints

def thetaLeftSin := FP.Value.ofBits .fp32 0x3c23d657
theorem thetaLeft_sin_word : thetaLeftSin.toRat? = some (10737239/1073741824) := by decide +kernel

theorem thetaLeft_sin_midpoints :
    |Real.sin (5368709/536870912) - ((10737239/1073741824) : ℝ)| < (1/2147483648) := by
  have projection : (taylor (5368709/536870912)).im = (1160220345614425809804601105872113213718755078241480053259153900341165814909860985265806268015656641833584496759627664888667384586963025974771/116023970877830076388614768470129363310794952982842857677439404090788159047809758510508952647628994079113366215766658821900684349466606567424000) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_im_le_norm (Complex.exp ((((5368709/536870912) : ℝ) : ℂ) * Complex.I) -
    taylor (5368709/536870912))).trans (taylor_bound (5368709/536870912) (by norm_num) (by norm_num))
  rw [Complex.sub_im,Complex.exp_ofReal_mul_I_im,projection] at bound
  have rationalBound :
      |Real.sin (5368709/536870912) - (1160220345614425809804601105872113213718755078241480053259153900341165814909860985265806268015656641833584496759627664888667384586963025974771/116023970877830076388614768470129363310794952982842857677439404090788159047809758510508952647628994079113366215766658821900684349466606567424000)| ≤ (476340856001571482622412825527131308608120851481882480248735050917643853711211545694692905047191743833032641/498319160472336589534282217321817568309166606823167722831784757591663757974389413232293623936779141511169544573189079207253327840978110251184898965504000) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean thetaLeft_sin_midpoints

def thetaRightPhase := FP.Value.ofBits .fp32 0x3a83126f
theorem thetaRight_phase_word : thetaRightPhase.toRat? = some (8589935/8589934592) := by decide +kernel

def thetaRightCos := FP.Value.ofBits .fp32 0x3f7ffff8
theorem thetaRight_cos_word : thetaRightCos.toRat? = some (2097151/2097152) := by decide +kernel

theorem thetaRight_cos_midpoints :
    |Real.cos (8589935/8589934592) - ((2097151/2097152) : ℝ)| < (1/33554432) := by
  have projection : (taylor (8589935/8589934592)).re = (41526575942729453981414332171174152245602875958573916484996346757633971402622603647017266106088857820413978516560935203833928405458530808060452427767/41526596706028049127856851443484797359097217235263976902648729799305313164532451102691135328064928459264128714432423267271110653414842520932074913792) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_re_le_norm (Complex.exp ((((8589935/8589934592) : ℝ) : ℂ) * Complex.I) -
    taylor (8589935/8589934592))).trans (taylor_bound (8589935/8589934592) (by norm_num) (by norm_num))
  rw [Complex.sub_re,Complex.exp_ofReal_mul_I_re,projection] at bound
  have rationalBound :
      |Real.cos (8589935/8589934592) - (41526575942729453981414332171174152245602875958573916484996346757633971402622603647017266106088857820413978516560935203833928405458530808060452427767/41526596706028049127856851443484797359097217235263976902648729799305313164532451102691135328064928459264128714432423267271110653414842520932074913792)| ≤ (7029558146149119482249483123798853951612090634762590112671119677880251863956458771100350945769975391845703125/73538928162071952232395712584724118371961204669086000829733980296720785220290461455488968594589898237056263850783423951812945643081179515917835082946953235468496731635712) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean thetaRight_cos_midpoints

def thetaRightSin := FP.Value.ofBits .fp32 0x3a83126e
theorem thetaRight_sin_word : thetaRightSin.toRat? = some (4294967/4294967296) := by decide +kernel

theorem thetaRight_sin_midpoints :
    |Real.sin (8589935/8589934592) - ((4294967/4294967296) : ℝ)| < (1/17179869184) := by
  have projection : (taylor (8589935/8589934592)).im = (1070132121072593887475746721536178292999683551825214746730856833119657745251819124700537103177229372005349685760104955516852777559347530122530404982330759685/1070132248599430782376958997115785581583058296660397912342654021583741781364230867700665382938894592182714606326530686809753324532083636090360743152951956078592) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_im_le_norm (Complex.exp ((((8589935/8589934592) : ℝ) : ℂ) * Complex.I) -
    taylor (8589935/8589934592))).trans (taylor_bound (8589935/8589934592) (by norm_num) (by norm_num))
  rw [Complex.sub_im,Complex.exp_ofReal_mul_I_im,projection] at bound
  have rationalBound :
      |Real.sin (8589935/8589934592) - (1070132121072593887475746721536178292999683551825214746730856833119657745251819124700537103177229372005349685760104955516852777559347530122530404982330759685/1070132248599430782376958997115785581583058296660397912342654021583741781364230867700665382938894592182714606326530686809753324532083636090360743152951956078592)| ≤ (7029558146149119482249483123798853951612090634762590112671119677880251863956458771100350945769975391845703125/73538928162071952232395712584724118371961204669086000829733980296720785220290461455488968594589898237056263850783423951812945643081179515917835082946953235468496731635712) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean thetaRight_sin_midpoints

def frequencyLeftPhase := FP.Value.ofBits .fp32 0x3dcccccc
theorem frequencyLeft_phase_word : frequencyLeftPhase.toRat? = some (3355443/33554432) := by decide +kernel

def frequencyLeftCos := FP.Value.ofBits .fp32 0x3f7eb898
theorem frequencyLeft_cos_word : frequencyLeftCos.toRat? = some (2086675/2097152) := by decide +kernel

theorem frequencyLeft_cos_midpoints :
    |Real.cos (3355443/33554432) - ((2086675/2097152) : ℝ)| < (1/33554432) := by
  have projection : (taylor (3355443/33554432)).re = (1285245309474656852694056007777917364021204243485502099624306344430887355889657509488268818824614532282110819073/1291698420525608275339214328234135365056625401899575928889010034342714963813034643905034449111622786667564236800) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_re_le_norm (Complex.exp ((((3355443/33554432) : ℝ) : ℂ) * Complex.I) -
    taylor (3355443/33554432))).trans (taylor_bound (3355443/33554432) (by norm_num) (by norm_num))
  rw [Complex.sub_re,Complex.exp_ofReal_mul_I_re,projection] at bound
  have rationalBound :
      |Real.cos (3355443/33554432) - (1285245309474656852694056007777917364021204243485502099624306344430887355889657509488268818824614532282110819073/1291698420525608275339214328234135365056625401899575928889010034342714963813034643905034449111622786667564236800)| ≤ (556071824904252011643749442094487897714741924789952816859972747870253842852449801809915399826433437/58172925253541876707768547106883851504899612100856747297049093984147709628795398432616650518694945066588026658202055530774528000) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean frequencyLeft_cos_midpoints

def frequencyLeftSin := FP.Value.ofBits .fp32 0x3dcc7576
theorem frequencyLeft_sin_word : frequencyLeftSin.toRat? = some (6699707/67108864) := by decide +kernel

theorem frequencyLeft_sin_midpoints :
    |Real.sin (3355443/33554432) - ((6699707/67108864) : ℝ)| < (1/268435456) := by
  have projection : (taylor (3355443/33554432)).im = (21635001672045241256398585766432836514672158656489304697137011350510202344777905724163544089619966806371858135508941841/216711034080169635667534720550789875927938565987559956673715613723351469743234658362778464401867036024436453946687488000) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_im_le_norm (Complex.exp ((((3355443/33554432) : ℝ) : ℂ) * Complex.I) -
    taylor (3355443/33554432))).trans (taylor_bound (3355443/33554432) (by norm_num) (by norm_num))
  rw [Complex.sub_im,Complex.exp_ofReal_mul_I_im,projection] at bound
  have rationalBound :
      |Real.sin (3355443/33554432) - (21635001672045241256398585766432836514672158656489304697137011350510202344777905724163544089619966806371858135508941841/216711034080169635667534720550789875927938565987559956673715613723351469743234658362778464401867036024436453946687488000)| ≤ (556071824904252011643749442094487897714741924789952816859972747870253842852449801809915399826433437/58172925253541876707768547106883851504899612100856747297049093984147709628795398432616650518694945066588026658202055530774528000) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean frequencyLeft_sin_midpoints

def frequencyRightPhase := FP.Value.ofBits .fp32 0x3dcd0000
theorem frequencyRight_phase_word : frequencyRightPhase.toRat? = some (205/2048) := by decide +kernel

def frequencyRightCos := FP.Value.ofBits .fp32 0x3f7eb7f4
theorem frequencyRight_cos_word : frequencyRightCos.toRat? = some (4173309/4194304) := by decide +kernel

theorem frequencyRight_cos_midpoints :
    |Real.cos (205/2048) - ((4173309/4194304) : ℝ)| < (1/33554432) := by
  have projection : (taylor (205/2048)).re = (79233404483162633011223256745063515706966112327323625407/79632009580318903351306635787227130043237631899448901632) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_re_le_norm (Complex.exp ((((205/2048) : ℝ) : ℂ) * Complex.I) -
    taylor (205/2048))).trans (taylor_bound (205/2048) (by norm_num) (by norm_num))
  rw [Complex.sub_re,Complex.exp_ofReal_mul_I_re,projection] at bound
  have rationalBound :
      |Real.cos (205/2048) - (79233404483162633011223256745063515706966112327323625407/79632009580318903351306635787227130043237631899448901632)| ≤ (77830848284488591731485157470703125/8016020551458477542447971865013837610772922538233267021856899072) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean frequencyRight_cos_midpoints

def frequencyRightSin := FP.Value.ofBits .fp32 0x3dcca868
theorem frequencyRight_sin_word : frequencyRightSin.toRat? = some (1676557/16777216) := by decide +kernel

theorem frequencyRight_sin_midpoints :
    |Real.sin (205/2048) - ((1676557/16777216) : ℝ)| < (1/268435456) := by
  have projection : (taylor (205/2048)).im = (48891944545969713256626570992622845082443868068373796380055/489259066861479342190427970276723486985652010390214051627008) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_im_le_norm (Complex.exp ((((205/2048) : ℝ) : ℂ) * Complex.I) -
    taylor (205/2048))).trans (taylor_bound (205/2048) (by norm_num) (by norm_num))
  rw [Complex.sub_im,Complex.exp_ofReal_mul_I_im,projection] at bound
  have rationalBound :
      |Real.sin (205/2048) - (48891944545969713256626570992622845082443868068373796380055/489259066861479342190427970276723486985652010390214051627008)| ≤ (77830848284488591731485157470703125/8016020551458477542447971865013837610772922538233267021856899072) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean frequencyRight_sin_midpoints

def angleLeftPhase := FP.Value.ofBits .fp32 0x3f99999a
theorem angleLeft_phase_word : angleLeftPhase.toRat? = some (5033165/4194304) := by decide +kernel

def angleLeftCos := FP.Value.ofBits .fp32 0x3eb986f3
theorem angleLeft_cos_word : angleLeftCos.toRat? = some (12158707/33554432) := by decide +kernel

theorem angleLeft_cos_midpoints :
    |Real.cos (5033165/4194304) - ((12158707/33554432) : ℝ)| < (1/67108864) := by
  have projection : (taylor (5033165/4194304)).re = (658937940693002319094109789608979815981917781562563567289276887869056293880213836847851845360745340863/1818473631024784759102042927058301277543069796460597514020798846340250674653211222582323784194497445888) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_re_le_norm (Complex.exp ((((5033165/4194304) : ℝ) : ℂ) * Complex.I) -
    taylor (5033165/4194304))).trans (taylor_bound (5033165/4194304) (by norm_num) (by norm_num))
  rw [Complex.sub_re,Complex.exp_ofReal_mul_I_re,projection] at bound
  have rationalBound :
      |Real.cos (5033165/4194304) - (658937940693002319094109789608979815981917781562563567289276887869056293880213836847851845360745340863/1818473631024784759102042927058301277543069796460597514020798846340250674653211222582323784194497445888)| ≤ (1356902596756317692728067353472342680218082913554198578850248601549192096446164062828610898185157470703125/767782234412465013304444128313689781603123593928079069217249608547621857140160430968464079663758858640866313389473792) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean angleLeft_cos_midpoints

def angleLeftSin := FP.Value.ofBits .fp32 0x3f6e9a1d
theorem angleLeft_sin_word : angleLeftSin.toRat? = some (15637021/16777216) := by decide +kernel

theorem angleLeft_sin_midpoints :
    |Real.sin (5033165/4194304) - ((15637021/16777216) : ℝ)| < (1/33554432) := by
  have projection : (taylor (5033165/4194304)).im = (1938784841108849724048008388773033124588820270418455572263813883457628242818061732963277402107161866447874085/2080153970318666949338382288308820349528365768974691816940225277563717845191089757378708448366032022348496896) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_im_le_norm (Complex.exp ((((5033165/4194304) : ℝ) : ℂ) * Complex.I) -
    taylor (5033165/4194304))).trans (taylor_bound (5033165/4194304) (by norm_num) (by norm_num))
  rw [Complex.sub_im,Complex.exp_ofReal_mul_I_im,projection] at bound
  have rationalBound :
      |Real.sin (5033165/4194304) - (1938784841108849724048008388773033124588820270418455572263813883457628242818061732963277402107161866447874085/2080153970318666949338382288308820349528365768974691816940225277563717845191089757378708448366032022348496896)| ≤ (1356902596756317692728067353472342680218082913554198578850248601549192096446164062828610898185157470703125/767782234412465013304444128313689781603123593928079069217249608547621857140160430968464079663758858640866313389473792) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean angleLeft_sin_midpoints

def angleRightPhase := FP.Value.ofBits .fp32 0x3f99a000
theorem angleRight_phase_word : angleRightPhase.toRat? = some (1229/1024) := by decide +kernel

def angleRightCos := FP.Value.ofBits .fp32 0x3eb96f18
theorem angleRight_cos_word : angleRightCos.toRat? = some (1519075/4194304) := by decide +kernel

theorem angleRight_cos_midpoints :
    |Real.cos (1229/1024) - ((1519075/4194304) : ℝ)| < (1/67108864) := by
  have projection : (taylor (1229/1024)).re = (44007537084179109601036130945288441262682439426935207/121508803680906529771891228923381240910701952971571200) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_re_le_norm (Complex.exp ((((1229/1024) : ℝ) : ℂ) * Complex.I) -
    taylor (1229/1024))).trans (taylor_bound (1229/1024) (by norm_num) (by norm_num))
  rw [Complex.sub_re,Complex.exp_ofReal_mul_I_re,projection] at bound
  have rationalBound :
      |Real.cos (1229/1024) - (44007537084179109601036130945288441262682439426935207/121508803680906529771891228923381240910701952971571200)| ≤ (27091317506653870097818806714474233050101651808321/15289345839421229443450874071147608968301625324694189113344000) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean angleRight_cos_midpoints

def angleRightSin := FP.Value.ofBits .fp32 0x3f6e9ec0
theorem angleRight_sin_word : angleRightSin.toRat? = some (244347/262144) := by decide +kernel

theorem angleRight_sin_midpoints :
    |Real.sin (1229/1024) - ((244347/262144) : ℝ)| < (1/33554432) := by
  have projection : (taylor (1229/1024)).im = (1739666714142755852248716668580394196690205678536270206651/1866375224538724297296249276263135860388381997643333632000) := by
    unfold taylor
    norm_num [Finset.sum_range_succ,pow_succ,Complex.mul_re,Complex.mul_im,Nat.factorial]
  have bound := (Complex.abs_im_le_norm (Complex.exp ((((1229/1024) : ℝ) : ℂ) * Complex.I) -
    taylor (1229/1024))).trans (taylor_bound (1229/1024) (by norm_num) (by norm_num))
  rw [Complex.sub_im,Complex.exp_ofReal_mul_I_im,projection] at bound
  have rationalBound :
      |Real.sin (1229/1024) - (1739666714142755852248716668580394196690205678536270206651/1866375224538724297296249276263135860388381997643333632000)| ≤ (27091317506653870097818806714474233050101651808321/15289345839421229443450874071147608968301625324694189113344000) := by
    norm_num at bound ⊢
    exact bound
  have interval := abs_le.mp rationalBound
  apply abs_lt.mpr
  constructor <;> linarith only [interval.1,interval.2]

#axiomsClean angleRight_sin_midpoints

end
end VeriTile.Triton.FP.RotaryAngle
