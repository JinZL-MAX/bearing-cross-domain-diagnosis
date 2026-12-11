# 小论文公式 LaTeX 源码

共 11 个。在 WPS 中：插入 → 公式 → 选择 LaTeX 输入，粘贴下面的代码即可。

## (1)　来自 02_实验研究.md

```latex
f_{\mathrm{BPFO}} = \frac{Z}{2}\left(1 - \frac{d}{D}\cos\alpha\right) f_r
```

## (2)　来自 03_方法框架.md

```latex
x(t) = \sum_{k} A_k\, h(t - kT) + n(t)
```

## (3)　来自 03_方法框架.md

```latex
z(t) = x(t) + \mathrm{j}\,\mathcal{H}\{x\}(t)
```

## (4)　来自 03_方法框架.md

```latex
e(t) = \left|z(t)\right| = \sqrt{x^2(t) + \mathcal{H}^2\{x\}(t)}
```

## (5)　来自 03_方法框架.md

```latex
\nu = \frac{f}{f_r}
```

## (6)　来自 03_方法框架.md

```latex
\bar{S}[k] = \frac{S[k]}{\sqrt{\sum_{i} S^{2}[i]} + \varepsilon}
```

## (7)　来自 03_方法框架.md

```latex
\mathrm{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\mathsf{T}}}{\sqrt{d_k}}\right)\mathbf{V}
```

## (8)　来自 03_方法框架.md

```latex
\mathrm{MultiHead}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathrm{Concat}\left(\mathrm{head}_1, \cdots, \mathrm{head}_h\right)\mathbf{W}^{O}
```

## (9)　来自 03_方法框架.md

```latex
\mathcal{D}_s^{(i)} = \left(\mathcal{B}\setminus\{b_i\}\right)\times\{c_1,c_2,c_3\},\qquad \mathcal{D}_t^{(i)} = \{b_i\}\times\{c_4\}
```

## (10)　来自 03_方法框架.md

```latex
\hat{A} = \frac{\sum_{c=1}^{3} n_c \cdot \bar{r}_c}{\sum_{c=1}^{3} n_c},\qquad \bar{r}_c = \frac{1}{|\mathcal{T}_c|}\sum_{b \in \mathcal{T}_c} r_b
```

## (11)　来自 04_结果分析.md

```latex
\mathrm{MMD}^2(\mathcal{D}_s, \mathcal{D}_t) = \left\|\frac{1}{n_s}\sum_{i=1}^{n_s}\phi(\mathbf{x}_i^{s}) - \frac{1}{n_t}\sum_{j=1}^{n_t}\phi(\mathbf{x}_j^{t})\right\|_{\mathcal{H}}^2
```

---

## 纯代码清单（方便逐条复制）

(1)
f_{\mathrm{BPFO}} = \frac{Z}{2}\left(1 - \frac{d}{D}\cos\alpha\right) f_r

(2)
x(t) = \sum_{k} A_k\, h(t - kT) + n(t)

(3)
z(t) = x(t) + \mathrm{j}\,\mathcal{H}\{x\}(t)

(4)
e(t) = \left|z(t)\right| = \sqrt{x^2(t) + \mathcal{H}^2\{x\}(t)}

(5)
\nu = \frac{f}{f_r}

(6)
\bar{S}[k] = \frac{S[k]}{\sqrt{\sum_{i} S^{2}[i]} + \varepsilon}

(7)
\mathrm{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\mathsf{T}}}{\sqrt{d_k}}\right)\mathbf{V}

(8)
\mathrm{MultiHead}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathrm{Concat}\left(\mathrm{head}_1, \cdots, \mathrm{head}_h\right)\mathbf{W}^{O}

(9)
\mathcal{D}_s^{(i)} = \left(\mathcal{B}\setminus\{b_i\}\right)\times\{c_1,c_2,c_3\},\qquad \mathcal{D}_t^{(i)} = \{b_i\}\times\{c_4\}

(10)
\hat{A} = \frac{\sum_{c=1}^{3} n_c \cdot \bar{r}_c}{\sum_{c=1}^{3} n_c},\qquad \bar{r}_c = \frac{1}{|\mathcal{T}_c|}\sum_{b \in \mathcal{T}_c} r_b

(11)
\mathrm{MMD}^2(\mathcal{D}_s, \mathcal{D}_t) = \left\|\frac{1}{n_s}\sum_{i=1}^{n_s}\phi(\mathbf{x}_i^{s}) - \frac{1}{n_t}\sum_{j=1}^{n_t}\phi(\mathbf{x}_j^{t})\right\|_{\mathcal{H}}^2

