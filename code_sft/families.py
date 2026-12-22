"""The LeetCode-style program families of the benchmark "what will this code print?".

A family is a source template, a generator of arguments and a dict of mutations. In a template
  $F        the function name: the LeetCode-like name in half of the unmutated programs, otherwise a neutral one (f, solve, ...)
  $a .. $z  single-letter placeholders for parameters and locals, filled with random names
  $OP, $K1  mutations (upper case, two or more characters): one of the listed options. The first option is the original program
Mutations matter: a model that recognises "maximum subarray" and answers from memory is wrong when the program says min.
Held-out families (new=True) never appear in training.
"""
FAMS = {}
def fam(name, src, args, m=None, new=False, fn=None):
    FAMS[name] = dict(name=name, src=src.strip("\n"), args=args, m=m or {}, new=new, fn=fn or name)

WORDS = ("apple river stone cloud tiger lemon music table green house light paper queen robot sugar train unity voice water zebra bread chair dream "
         "eagle flame grape heart igloo jelly knife llama mango night ocean pearl quilt round snake torch uncle violet wheat yacht cat dog sun map "
         "key box red blue ice owl fox bee ant hat pen cup level noon radar civic kayak banana letter coffee summer hello pepper balloon cabbage").split()
class G:
    """Argument generator. scale stretches lengths (1 = normal, 2 = the "long" split)."""
    def __init__(s, r, scale=1): s.r, s.scale = r, scale
    def n(s, lo, hi): return s.r.randint(lo, hi) if s.scale == 1 else s.r.randint(hi + 1, 2 * hi)
    def ints(s, lo, hi, a=0, b=9): return [s.r.randint(a, b) for _ in range(s.n(lo, hi))]
    def uniq(s, lo, hi, a=0, b=20): k = s.n(lo, hi); return s.r.sample(range(a, max(b, a + 2 * k) + 1), k)
    def int(s, a, b): return s.r.randint(a, b)
    def big(s, lo, hi): return s.r.randint(10 ** (lo - 1), 10 ** hi - 1) if s.scale == 1 else s.r.randint(10 ** hi, 10 ** (hi + 2) - 1)
    def word(s): return s.r.choice(WORDS)
    def words(s, lo, hi): return s.r.sample(WORDS, s.n(lo, hi))
    def text(s, lo, hi): return " ".join(s.words(lo, hi))
    def letters(s, lo, hi, al="abc"): return "".join(s.r.choice(al) for _ in range(s.n(lo, hi)))
    def pick(s, xs): return s.r.choice(xs)
    def mat(s, r, c, a=0, b=9): return [[s.r.randint(a, b) for _ in range(c)] for _ in range(r)]
    def coin(s, p=.5): return s.r.random() < p
def near(g, w):                                    # a word, or the word with small damage: keeps True and False about equally common
    w = list(w); c = g.int(0, 2)
    if c == 0: g.r.shuffle(w)
    elif c == 1: w[g.int(0, len(w) - 1)] = g.pick("abcdefgh")
    return "".join(w)
def pal(g, lo, hi):
    h = g.letters(lo, hi, "abcdlnors"); w = h + (g.pick("abc") if g.coin() else "") + h[::-1]
    if g.coin(): i = g.int(0, len(w) - 1); w = w[:i] + g.pick("xyz") + w[i + 1:]
    return w
def brackets(g, lo, hi):
    out, st = "", []
    for _ in range(g.n(lo, hi)):
        if st and g.coin(.45): out += st.pop()
        else: o = g.pick("([{"); out += o; st.append({"(": ")", "[": "]", "{": "}"}[o])
    out += "".join(reversed(st))
    if g.coin(): i = g.int(0, len(out) - 1); out = out[:i] + g.pick("()[]{}") + out[i + 1:]
    return out

# ---------------------------------------------------------------- numbers are computed
fam("runningSum", """
def $F($x):
    $r = []
    $t = $S0
    for $v in $x:
        $t $OP $v
        $r.append($t)
    return $r
""", lambda g: [g.ints(3, 5)], dict(OP=["+=", "-="], S0=["0", "1", "10"]))
fam("maxSubArray", """
def $F($x):
    $t = $r = $x[0]
    for $v in $x[1:]:
        $t = $MM($t + $v, $v)
        $r = $MM($r, $t)
    return $r
""", lambda g: [g.ints(4, 6, -9, 9)], dict(MM=["max", "min"]))
fam("climbStairs", """
def $F($n):
    $a, $b = $S0, $S1
    for _ in range($n):
        $a, $b = $b, $a + $b
    return $a
""", lambda g: [g.n(3, 9)], dict(S0=["1", "2", "0", "3"], S1=["1", "3", "4", "2"]))
fam("subtractProductAndSum", """
def $F($n):
    $p, $s = 1, 0
    while $n > 0:
        $d = $n % 10
        $p *= $d
        $s += $d
        $n //= 10
    return $p $OP $s
""", lambda g: [g.big(2, 4)], dict(OP=["-", "+"]))
fam("addDigits", """
def $F($n):
    while $n >= 10:
        $n = $n // 10 + $n % 10
    return $n
""", lambda g: [g.big(2, 4)])
fam("sumOfDigits", """
def $F($n):
    return sum(int($c) for $c in str($n)$TL)
""", lambda g: [g.big(3, 6)], dict(TL=["", "[1:]", "[::2]", "[:-1]"]))
fam("gcd", """
def $F($a, $b):
    while $b:
        $a, $b = $b, $a % $b
    return $a
""", lambda g: (lambda k: [k * g.int(2, 12), k * g.int(2, 12)])(g.int(1, 15)))
fam("sumIfDivisible", """
def $F($x):
    $t = 0
    for $v in $x:
        if $v % $K1 == $K2:
            $t += $v
    return $t
""", lambda g: [g.ints(4, 7, 1, 20)], dict(K1=["2", "3"], K2=["0", "1"]))
fam("maxProfit", """
def $F($x):
    $m = $x[0]
    $r = 0
    for $v in $x:
        $m = min($m, $v)
        $r = max($r, $v - $m)
    return $r
""", lambda g: [g.ints(4, 7, 1, 20)])
fam("dotProduct", """
def $F($x, $y):
    $t = 0
    for $i in range(len($x)):
        $t += $x[$i] $OP $y[$i]
    return $t
""", lambda g: (lambda n: [[g.int(1, 9) for _ in range(n)] for _ in range(2)])(g.n(2, 4)), dict(OP=["*", "-"]))
fam("powMod", """
def $F($x, $n):
    $r = 1
    for _ in range($n):
        $r = $r * $x % $K1
    return $r
""", lambda g: [g.int(2, 9), g.n(2, 5)], dict(K1=["7", "10", "11", "13"]))
fam("getDecimalValue", """
def $F($x):
    $r = 0
    for $v in $x:
        $r = $r * $K1 + $v
    return $r
""", lambda g: [[1] + g.ints(2, 5, 0, 1)], dict(K1=["2", "3", "10"]))
fam("sumOfMultiples", """
def $F($n):
    $t = 0
    for $i in range(1, $n + 1):
        if $i % $K1 == 0 $OP $i % $K2 == 0:
            $t += $i
    return $t
""", lambda g: [g.n(6, 16)], dict(OP=["or", "and"], K1=["3", "2"], K2=["5", "3", "4"]))
fam("reverseInteger", """
def $F($n):
    $r = 0
    while $n:
        $r = $r * 10 + $n % 10
        $n //= 10
    return $r$TL
""", lambda g: [g.big(2, 5)], dict(TL=["", " + 1", " - 1"]))
fam("minCostClimbingStairs", """
def $F($x):
    $a = $b = 0
    for $v in $x:
        $a, $b = $b, $v + $MM($a, $b)
    return $MM($a, $b)
""", lambda g: [g.ints(3, 5, 1, 9)], dict(MM=["min", "max"]))
fam("diagonalSum", """
def $F($x):
    $t = 0
    for $i in range(len($x)):
        $t += $x[$i][$IX]
    return $t
""", lambda g: (lambda n: [g.mat(n, n)])(g.int(2, 3) if g.scale == 1 else 4), dict(IX=["$i", "-1", "0", "-$i - 1"]))
fam("alternatingSum", """
def $F($x):
    $t = 0
    for $i, $v in enumerate($x):
        if $i % 2 == $K1:
            $t += $v
        else:
            $t -= $v
    return $t
""", lambda g: [g.ints(3, 6)], dict(K1=["0", "1"]))
fam("sumOfDivisors", """
def $F($n):
    $t = 0
    for $i in range(1, $ND):
        if $n % $i == 0:
            $t += $i
    return $t
""", lambda g: [g.n(6, 28)], dict(ND=["$n", "$n + 1"]))
fam("calculate", """
def $F($a, $b):
    $t = $a $O1 $b
    $t = $t $O2 $K1
    if $t > $K2:
        $t -= $b
    return $t
""", lambda g: [g.int(2, 30), g.int(2, 12)], dict(O1=["+", "-", "*"], O2=["*", "+", "-"], K1=["2", "3", "5"], K2=["20", "10", "50"]))
fam("arithmeticTriplet", """
def $F($n):
    $r = []
    for $i in range($n):
        $r.append($i * $K1 $OP $K2)
    return $r
""", lambda g: [g.n(3, 5)], dict(K1=["2", "3", "4", "$i"], OP=["+", "-"], K2=["1", "2", "5"]))
fam("squaresSorted", """
def $F($x):
    return sorted($v * $v for $v in $x$TL)
""", lambda g: [g.uniq(3, 5, -9, 9)], dict(TL=["", " if $v > 0", " if $v < 5"]))
fam("coinChange", """
def $F($n):
    $r = 0
    for $c in $CC:
        $r += $n // $c
        $n %= $c
    return $r
""", lambda g: [g.big(2, 2)], dict(CC=["[25, 10, 5, 1]", "[10, 5, 1]", "[20, 7, 1]"]))
fam("average", """
def $F($x):
    $x = sorted($x)$SL
    return sum($x) // len($x)
""", lambda g: [g.ints(4, 6, 1, 30)], dict(SL=["[1:-1]", "[1:]", "[:-1]"]))
# ---------------------------------------------------------------- things are counted, positions are found
fam("countVowels", """
def $F($s):
    $r = 0
    for $c in $s:
        if $c $IN "aeiou":
            $r += 1
    return $r
""", lambda g: [g.text(1, 2)], dict(IN=["in", "not in"]))
fam("countLetter", """
def $F($s, $c):
    return $s.count($c)$TL
""", lambda g: (lambda s: [s, g.pick(s.replace(" ", ""))])(g.text(1, 3)), dict(TL=["", " + 1", " * 2"]))
fam("majorityElement", """
def $F($x):
    $d = {}
    for $v in $x:
        $d[$v] = $d.get($v, 0) + 1
    return max($d, key=$d.get)
""", lambda g: [g.ints(5, 8, 1, 4)])
fam("frequencies", """
def $F($s):
    $d = {}
    for $c in $s:
        $d[$c] = $d.get($c, 0) + 1
    return $RR
""", lambda g: [g.letters(4, 7)], dict(RR=["$d", "max($d.values())", "sorted($d.values())", "len($d)"]), fn="charFrequency")
fam("numIdenticalPairs", """
def $F($x):
    $r = 0
    for $i in range(len($x)):
        for $j in range($i + 1, len($x)):
            if $x[$i] $OP $x[$j]:
                $r += 1
    return $r
""", lambda g: [g.ints(3, 5, 1, 4)], dict(OP=["==", "<", ">"]))
fam("lengthOfLastWord", """
def $F($s):
    return len($s.split()[$K1])
""", lambda g: [g.text(2, 4)], dict(K1=["-1", "0", "1"]))
fam("findMaxConsecutiveOnes", """
def $F($x):
    $r = $t = 0
    for $v in $x:
        $t = $t + 1 if $v == $K1 else 0
        $r = max($r, $t)
    return $r
""", lambda g: [g.ints(6, 10, 0, 1)], dict(K1=["1", "0"]))
fam("countGreater", """
def $F($x, $k):
    return len([$v for $v in $x if $v $OP $k])
""", lambda g: [g.ints(5, 8, 1, 20), g.int(5, 15)], dict(OP=[">", "<", ">=", "!="]))
fam("twoSum", """
def $F($x, $t):
    $d = {}
    for $i, $v in enumerate($x):
        if $t - $v in $d:
            return [$d[$t - $v], $i]
        $d[$v] = $i
    return []
""", lambda g: (lambda x: [x, sum(g.r.sample(x, 2))])(g.uniq(4, 6, 1, 20)))
fam("searchBinary", """
def $F($x, $t):
    $l, $h = 0, len($x) - 1
    while $l <= $h:
        $m = ($l + $h) // 2
        if $x[$m] == $t:
            return $m
        if $x[$m] < $t:
            $l = $m + 1
        else:
            $h = $m - 1
    return $NF
""", lambda g: (lambda x: [x, g.pick(x) if g.coin(.7) else g.int(1, 25)])(sorted(g.uniq(5, 8, 1, 25))), dict(NF=["-1", "$l"]), fn="search")
fam("strStr", """
def $F($s, $t):
    for $i in range(len($s)):
        if $s[$i:].startswith($t):
            return $i
    return -1
""", lambda g: (lambda s: (lambda i: [s, s[i:i + 2]])(g.int(0, len(s) - 2)))(g.text(1, 2)))
fam("removeElement", """
def $F($x, $k):
    $r = 0
    for $v in $x:
        if $v != $k:
            $x[$r] = $v
            $r += 1
    return $RR
""", lambda g: (lambda x: [x, g.pick(x)])(g.ints(5, 7, 1, 4)), dict(RR=["$r", "$x", "$x[:$r]"]))
fam("numberOfSteps", """
def $F($n):
    $r = 0
    while $n > 0:
        if $n % 2 == 0:
            $n //= 2
        else:
            $n -= 1
        $r += 1
    return $r
""", lambda g: [g.n(4, 30)])
# ---------------------------------------------------------------- values are compared and put in order
fam("findMax", """
def $F($x):
    $r = $x[0]
    for $v in $x:
        if $v $OP $r:
            $r = $v
    return $r
""", lambda g: [g.uniq(4, 7, -20, 60)], dict(OP=[">", "<"]))
fam("findKthLargest", """
def $F($x, $k):
    $x = sorted($x$RV)
    return $x[$k$TL]
""", lambda g: [g.uniq(5, 7, 1, 50), g.int(1, 3)], dict(RV=[", reverse=True", ""], TL=[" - 1", ""]))
fam("secondHighest", """
def $F($x):
    $a = $b = -1
    for $v in $x:
        if $v > $a:
            $a, $b = $v, $a
        elif $v > $b:
            $b = $v
    return $RR
""", lambda g: [g.uniq(4, 7, 1, 60)], dict(RR=["$b", "[$a, $b]", "[$b, $a]"]))
fam("mergeSorted", """
def $F($x, $y):
    $r = []
    while $x and $y:
        if $x[0] $OP $y[0]:
            $r.append($x.pop(0))
        else:
            $r.append($y.pop(0))
    return $r$TL
""", lambda g: [sorted(g.uniq(2, 4, 1, 30)), sorted(g.uniq(2, 4, 1, 30))], dict(OP=["<=", ">"], TL=[" + $x + $y", ""]), fn="merge")
fam("sortByLength", """
def $F($x):
    return sorted($x, key=$KF)
""", lambda g: [g.words(3, 4)], dict(KF=["len", "lambda $w: $w[-1]", "lambda $w: $w[0]", "lambda $w: $w[1]"]))
fam("sortArray", """
def $F($x):
    $x.sort($RV)
    return $x$SL
""", lambda g: [g.uniq(4, 6, 1, 40)], dict(RV=["", "reverse=True"], SL=["", "[:3]", "[-2:]", "[::2]"]))
fam("partition", """
def $F($x, $k):
    $a = [$v for $v in $x if $v $OP $k]
    $b = [$v for $v in $x if not $v $OP $k]
    return $RR
""", lambda g: [g.uniq(4, 6, 1, 20), g.int(6, 14)], dict(OP=["<", ">"], RR=["$a + $b", "$b + $a", "$b"]))
fam("bubblePass", """
def $F($x):
    for $i in range(len($x) - 1):
        if $x[$i] $OP $x[$i + 1]:
            $x[$i], $x[$i + 1] = $x[$i + 1], $x[$i]
    return $x
""", lambda g: [g.uniq(4, 6, 1, 30)], dict(OP=[">", "<"]))
fam("longestWord", """
def $F($s):
    $r = ""
    for $w in $s.split():
        if len($w) $OP len($r)$EX:
            $r = $w
    return $r
""", lambda g: [g.text(3, 5)], dict(OP=[">", ">="], EX=["", " or $w < $r"]))
fam("leaders", """
def $F($x):
    $r = [$x[0]]
    for $v in $x:
        if $v $OP $r[-1]:
            $r.append($v)
    return $r
""", lambda g: [g.uniq(5, 7, 1, 40)], dict(OP=[">", "<"]))
fam("clamp", """
def $F($x, $a, $b):
    return [min(max($v, $a), $b) for $v in $x]
""", lambda g: [g.ints(4, 6, 0, 20), g.int(3, 7), g.int(10, 16)])
# ---------------------------------------------------------------- pieces are moved
fam("reverseWords", """
def $F($s):
    return $JJ.join($s.split()[$SL])
""", lambda g: [g.text(3, 4)], dict(JJ=['" "', '"-"', '""'], SL=["::-1", "1:", ":-1", "::2"]))
fam("rotate", """
def $F($x, $k):
    return $RR
""", lambda g: [g.uniq(4, 7, 1, 30), g.int(1, 3)], dict(RR=["$x[-$k:] + $x[:-$k]", "$x[$k:] + $x[:$k]", "$x[$k:]", "$x[:$k] + $x[$k:][::-1]"]))
fam("reverseString", """
def $F($s):
    $l, $h = $K1, len($s) - 1
    while $l < $h:
        $s[$l], $s[$h] = $s[$h], $s[$l]
        $l += 1
        $h -= 1
    return "".join($s)
""", lambda g: [list(g.word())], dict(K1=["0", "1"]))
fam("removeDuplicates", """
def $F($x):
    $r = []
    for $v in $x:
        if $v not in $r$TL:
            $r.append($v)
    return $r
""", lambda g: [g.ints(5, 8, 1, 5)], dict(TL=["", "[-1:]"]))
fam("moveZeroes", """
def $F($x):
    $a = [$v for $v in $x if $v != $K1]
    $b = [$v for $v in $x if $v == $K1]
    return $RR
""", lambda g: [g.ints(4, 7, 0, 3)], dict(K1=["0", "1"], RR=["$a + $b", "$b + $a"]))
fam("flatten", """
def $F($x):
    $r = []
    for $y in $x$RV:
        for $v in $y$R2:
            $r.append($v)
    return $r
""", lambda g: [g.mat(g.int(2, 3) if g.scale == 1 else 4, g.int(2, 3))], dict(RV=["", "[::-1]"], R2=["", "[::-1]"]))
fam("filterWords", """
def $F($x, $c):
    return [$w for $w in $x if $CC]
""", lambda g: (lambda x: [x, g.pick(g.pick(x))])(g.words(3, 5)), dict(CC=["$c in $w", "$c not in $w", "$w[0] != $c", "$w[-1] != $c"]))
fam("removeAdjacentDuplicates", """
def $F($s):
    $t = []
    for $c in $s:
        if $t and $t[-1] == $c:
            $t.pop()
        else:
            $t.append($c)
    return "".join($t)
""", lambda g: [g.letters(5, 8)])
fam("everyKth", """
def $F($x):
    $r = []
    for $i in range($K1, len($x), $K2):
        $r.append($x[$i])
    return $r
""", lambda g: [g.uniq(5, 8, 1, 30)], dict(K1=["0", "1", "2"], K2=["2", "3"]))
fam("defangString", """
def $F($s):
    $r = ""
    for $c in $s:
        if $c == "$C1":
            $r += "$C2"
        else:
            $r += $c
    return $r
""", lambda g: [g.pick([w for w in WORDS if len(w) > 3])], dict(C1=["a", "e", "l", "r"], C2=["[a]", "x", "", "o"]))
fam("toUpper", """
def $F($s):
    $r = ""
    for $c in $s:
        $r $AC
    return $r
""", lambda g: [g.word()], dict(AC=["+= $c.upper()", "= $c + $r", "+= $c + $c", "+= $c.upper() if $c in 'aeiou' else $c"]))
fam("romanLookup", """
def $F($s):
    $d = {"a": "$C1", "b": "$C2", "c": "$C3"}
    return "".join($d[$c] for $c in $s)
""", lambda g: [g.letters(3, 6)], dict(C1=["b", "x", "c"], C2=["c", "y", "a"], C3=["a", "z", "b"]), fn="encode")
fam("stackOps", """
def $F($x):
    $t = []
    for $v in $x:
        if $v == 0:
            $t.pop($PP)
        else:
            $t.append($v)
    return $t
""", lambda g: [(lambda k: sum([[g.int(1, 9), g.int(1, 9), 0] if g.coin(.6) else [g.int(1, 9)] for _ in range(k)], []))(g.n(2, 3)) + [g.int(1, 9)]], dict(PP=["", "0"]))
fam("longestCommonPrefix", """
def $F($s, $t):
    $r = ""
    for $a, $b in zip($s, $t):
        if $a != $b:
            $ST
        $r += $a
    return $r
""", lambda g: (lambda w: [w + g.letters(1, 3), w + g.letters(1, 3)])(g.word()), dict(ST=["break", "continue"]))
# ---------------------------------------------------------------- True or False
fam("isValidParentheses", """
def $F($s):
    $d = {")": "(", "]": "[", "}": "{"}
    $t = []
    for $c in $s:
        if $c not in $d:
            $t.append($c)
        elif not $t or $t.pop() != $d[$c]:
            return False
    return not $t
""", lambda g: [brackets(g, 3, 5)], fn="isValid")
fam("isPalindrome", """
def $F($s):
    $l, $h = 0, len($s) - 1
    while $l < $h:
        if $s[$l] != $s[$h]:
            return $TF
        $l += 1
        $h -= 1
    return $FT
""", lambda g: [pal(g, 1, 3)], dict(TF=["False", "$s[$l]", "$l"], FT=["True", "$s[0]", "-1"]))
fam("isAnagram", """
def $F($s, $t):
    return sorted($s) $OP sorted($t)
""", lambda g: (lambda w: [w, near(g, w)])(g.word()), dict(OP=["==", "!="]))
fam("containsDuplicate", """
def $F($x):
    return len(set($x)) $OP len($x)
""", lambda g: [g.uniq(4, 7, 1, 20) if g.coin() else g.ints(4, 7, 1, 9)], dict(OP=["<", "=="]))
fam("isSubsequence", """
def $F($s, $t):
    $i = 0
    for $c in $t:
        if $i < len($s) and $s[$i] == $c:
            $i += 1
    return $RR
""", lambda g: (lambda w: [("".join(c for c in w if g.coin(.5)) or w[0]) if g.coin(.6) else w[0] + g.pick("abcde") + w[-1], w])(g.word()), dict(RR=["$i == len($s)", "$i"]))
fam("isMonotonic", """
def $F($x):
    return all($x[$i] $OP $x[$i + 1] for $i in range(len($x) - 1))
""", lambda g: [(lambda x: sorted(x, reverse=g.coin()) if g.coin(.75) else x)(g.uniq(4, 6, 1, 30))], dict(OP=["<=", ">="]))
fam("canConstruct", """
def $F($s, $t):
    for $c in $s:
        if $c not in $t:
            return $TF
        $t = $t.replace($c, "", 1)
    return $FT
""", lambda g: (lambda w: ["".join(g.r.sample(w, min(3, len(w)))) if g.coin() else g.letters(2, 3, w + "z"), w])(g.word()), dict(TF=["False", "$c"], FT=["True", "$t"]))
fam("intersection", """
def $F($x, $y):
    return $RR
""", lambda g: [g.uniq(3, 5, 1, 9), g.uniq(3, 5, 1, 9)], dict(RR=["[$v for $v in $x if $v in $y]", "[$v for $v in $x if $v not in $y]", "sorted(set($x) | set($y))", "sorted(set($x) - set($y))"]))

# ================================================================ held-out families
fam("tribonacci", """
def $F($n):
    $a, $b, $c = $S0, 1, 1
    for _ in range($n):
        $a, $b, $c = $b, $c, $a + $b + $c
    return $a
""", lambda g: [g.n(3, 8)], dict(S0=["0", "1", "2"]), new=True)
fam("collatz", """
def $F($n):
    $r = [$n]
    while $n != 1 and len($r) < $K1:
        $n = $n // 2 if $n % 2 == 0 else 3 * $n + 1
        $r.append($n)
    return $RR
""", lambda g: [g.n(3, 24)], dict(K1=["6", "4", "5"], RR=["$r", "$n", "max($r)"]), new=True)
fam("maximumWealth", """
def $F($x):
    return $MM(sum($y) for $y in $x)
""", lambda g: [g.mat(g.int(2, 3) if g.scale == 1 else 5, g.int(2, 3), 1, 9)], dict(MM=["max", "min", "list"]), new=True)
fam("missingNumber", """
def $F($x):
    $n = len($x)
    return $n * ($n + 1) // 2 - sum($x)
""", lambda g: [(lambda x: x[1:])((lambda n: g.r.sample(range(n + 1), n + 1))(g.n(4, 8)))], new=True)
fam("rob", """
def $F($x):
    $a = $b = 0
    for $v in $x:
        $a, $b = $b, max($b, $a + $v)
    return $b
""", lambda g: [g.ints(4, 6, 1, 9)], new=True)
fam("hammingDistance", """
def $F($s, $t):
    $r = 0
    for $a, $b in zip($s, $t):
        if $a $OP $b:
            $r += 1
    return $r
""", lambda g: (lambda n: ["".join(g.pick("abc") for _ in range(n)) for _ in range(2)])(g.n(4, 8)), dict(OP=["!=", "=="]), new=True)
fam("firstUniqChar", """
def $F($s):
    for $i, $c in enumerate($s):
        if $s.count($c) == 1:
            return $RR
    return -1
""", lambda g: (lambda w: [w[0] + w if g.coin() else w[:2] + w])(g.word()), dict(RR=["$i", "$c"]), new=True)
fam("nextGreaterElement", """
def $F($x):
    $r = []
    for $i in range(len($x)):
        $t = [$v for $v in $x[$i:] if $v $OP $x[$i]]
        $r.append($t[0] if $t else -1)
    return $r
""", lambda g: [g.uniq(3, 5, 1, 20)], dict(OP=[">", "<"]), new=True)
fam("shuffleArray", """
def $F($x, $n):
    $r = []
    for $i in range($n):
        $r.append($x[$i])
        $r.append($x[$i + $n])
    return $r
""", lambda g: (lambda n: [g.r.sample(range(1, 30), 2 * n), n])(g.n(2, 4)), new=True, fn="shuffle")
fam("runLength", """
def $F($s):
    $r = ""
    $i = 0
    while $i < len($s):
        $j = $i
        while $j < len($s) and $s[$j] == $s[$i]:
            $j += 1
        $r += $s[$i] + str($j - $i)
        $i = $j
    return $r
""", lambda g: ["".join(c * g.int(1, 4) for c in g.r.sample("abcdwxyz", g.n(2, 4)))], new=True, fn="compress")
fam("transpose", """
def $F($x):
    return [list($y) for $y in zip(*$x$RV)]
""", lambda g: [g.mat(2, g.int(2, 3) if g.scale == 1 else 5)], dict(RV=["", "[::-1]"]), new=True)
fam("wordPattern", """
def $F($s, $t):
    return len(set(zip($s, $t))) == len(set($s)) == len(set($t))
""", lambda g: (lambda p: [p, "".join(dict(zip("abc", g.r.sample("xyz", 3)))[c] for c in p) if g.coin() else g.letters(len(p), len(p), "xyz")[:len(p)]])("".join(g.pick("abc") for _ in range(g.n(3, 5)))), new=True, fn="isIsomorphic")
fam("backspaceString", """
def $F($s):
    $t = ""
    for $c in $s:
        if $c == "#":
            $t = $t[:-1]
        else:
            $t += $c
    return $t
""", lambda g: [(lambda s: s + g.pick("abcd"))("".join(g.pick("abcdef") + ("#" if g.coin(.35) else "") for _ in range(g.n(4, 6))))], new=True)
fam("maxNumberByK", """
def $F($x, $k):
    $r = None
    for $v in $x:
        if $v $OP $k and ($r is None or $v > $r):
            $r = $v
    return $r
""", lambda g: [g.uniq(4, 7, 1, 40), g.int(12, 30)], dict(OP=["<", "<=", "!="]), new=True, fn="floorValue")
fam("evenOddIndex", """
def $F($x):
    return $x[::2] + $x[1::2]$RV
""", lambda g: [g.uniq(4, 7, 1, 30)], dict(RV=["", "[::-1]"]), new=True, fn="oddEvenList")
fam("isPowerOfTwo", """
def $F($n):
    while $n % $K1 == 0:
        $n //= $K1
    return $n == 1
""", lambda g: [g.pick([2, 4, 8, 16, 32, 64, 3, 9, 27, 81]) * (1 if g.coin(.6) else g.int(1, 5))], dict(K1=["2", "3"]), new=True)
