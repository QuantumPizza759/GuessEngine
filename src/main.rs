use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, Write};
use std::time::Instant;

// Kullanıcı cevap ölçeği:
// 1 Evet (1.0), 2 Genellikle (0.60), 3 Herhalde (0.25), 4 Bilmiyorum (None),
// 5 Herhalde değil (-0.35), 6 Hayır (-1.0)
const VALS: [f64; 5] = [1.0, 0.60, 0.25, -0.35, -1.0];
const SAVE: &str = "ogrenilen.tsv";
const MAX_GROUPS: usize = 32;
const MAX_WRONG_GUESSES: usize = 4;

// Aynı gruptaki ardışık soruların korelasyonunu sönümleme tablosu (0.94^k, alt sınır 0.60).
fn damp(k: usize) -> f64 {
    0.94f64.powi(k.min(20) as i32).max(0.60)
}

// Soru netliği: kesin (nesnel), orta, yumuşak (yoruma açık).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Clarity {
    High,   // 'h' — nesnel, tartışmasız sorular (ör. canlı mı, yenir mi?)
    Medium, // 'm' — çoğu zaman net sorular (ör. metal içerir mi, dışarıda mı?)
    Soft,   // 's' — yoruma/türe göre değişebilen sorular (ör. renk, oda)
}

impl Clarity {
    fn from_str(s: &str) -> Self {
        match s.trim() {
            "h" | "H" => Clarity::High,
            "s" | "S" => Clarity::Soft,
            _ => Clarity::Medium,
        }
    }

    // Etiket nesnede yoksa varsayılan hayır değeri.
    fn missing_default(self) -> f64 {
        match self {
            Clarity::High => -0.95,
            Clarity::Medium => -0.82,
            Clarity::Soft => -0.58,
        }
    }

    // Gaussian kesinliği (beta): net sorularda daha keskin, yumuşak sorularda daha esnek.
    fn beta(self) -> f64 {
        match self {
            Clarity::High => 3.0,
            Clarity::Medium => 2.35,
            Clarity::Soft => 1.65,
        }
    }

    // Hata payı (düzgün gürültü tabanı).
    fn noise(self) -> f64 {
        match self {
            Clarity::High => 0.024,
            Clarity::Medium => 0.036,
            Clarity::Soft => 0.065,
        }
    }

    // Bilgi kazancı birbirine çok yakınsa daha net ve keyifli soruyu tercih etmek için küçük bonus.
    fn tie_bonus(self) -> f64 {
        match self {
            Clarity::High => 0.035,
            Clarity::Medium => 0.012,
            Clarity::Soft => 0.0,
        }
    }
}

struct Question {
    id: String,
    text: String,
    group_name: String,
    group: usize,
    clarity: Clarity,
}

struct Object {
    name: String,
    base: Vec<Option<f64>>,
    seen: Vec<(f64, f64)>,
    games: f64,
    fresh: bool,
    table: Vec<[f64; 5]>,
    log_table: Vec<[f64; 5]>,
}

impl Object {
    fn value(&self, q: usize) -> f64 {
        let (sum, n) = self.seen[q];
        let w = if self.base[q].is_some() { 3.5 } else { 0.35 };
        (w * self.base[q].unwrap_or(0.0) + sum) / (w + n)
    }

    fn prior(&self) -> f64 {
        if self.fresh {
            (0.28 + 0.25 * self.games).min(1.0)
        } else {
            1.0 + 0.45 * (1.0 + self.games).log2()
        }
    }

    fn rebuild_tables(&mut self, qs: &[Question]) {
        self.table.resize(qs.len(), [0.2; 5]);
        self.log_table.resize(qs.len(), [0.2f64.ln(); 5]);
        for (q, qdef) in qs.iter().enumerate() {
            let d = dist(self.value(q), qdef.clarity);
            self.table[q] = d;
            self.log_table[q] = d.map(|x| x.ln());
        }
    }
}

fn dist(m: f64, clarity: Clarity) -> [f64; 5] {
    let beta = clarity.beta();
    let eps = clarity.noise();
    let r = VALS.map(|a| (-beta * (a - m).powi(2)).exp());
    let t: f64 = r.iter().sum();
    r.map(|x| (1.0 - eps) * (x / t) + eps / 5.0)
}

#[inline]
fn damped_dist(base: [f64; 5], pow: f64) -> [f64; 5] {
    if (pow - 1.0).abs() < 1e-12 {
        return base;
    }
    let raw = base.map(|x| x.powf(pow));
    let s = raw[0] + raw[1] + raw[2] + raw[3] + raw[4];
    raw.map(|x| x / s)
}

#[inline]
fn entropy(w: &[f64]) -> f64 {
    let t: f64 = w.iter().sum();
    if t <= 0.0 {
        return 0.0;
    }
    let inv = 1.0 / t;
    let mut h = 0.0;
    for &x in w {
        if x > 0.0 {
            let p = x * inv;
            h -= p * p.log2();
        }
    }
    h
}

// H(X | A) — p_ans: kullanıcının gerçek cevap olasılığı, l_upd: sönümlenmiş güncelleme olasılığı.
// Normalize edilmiş dağılımlarda ara bellek ayırmadan beklenen kalan entropiyi hesaplar.
#[inline]
fn expected_rem_entropy(w: &[f64], d: &[[f64; 5]]) -> f64 {
    let mut e = 0.0;
    for a in 0..5 {
        let mut t = 0.0;
        let mut tl = 0.0;
        for (x, p) in w.iter().zip(d) {
            let v = *x * p[a];
            if v > 0.0 {
                t += v;
                tl += v * v.log2();
            }
        }
        if t > 0.0 {
            e += t * t.log2() - tl;
        }
    }
    e
}

// İki olasılıklı bir soru (gerçek cevap dağılımı p_ans, Bayes güncellemesi l_upd) için
// beklenen kalan entropiyi tam matematiksel doğrulukla hesaplar.
#[inline]
fn expected_rem_entropy_split(w: &[f64], p_ans: &[[f64; 5]], l_upd: &[[f64; 5]]) -> f64 {
    let mut e = 0.0;
    for a in 0..5 {
        let mut pa = 0.0;
        let mut z = 0.0;
        let mut zl = 0.0;
        for i in 0..w.len() {
            let wi = w[i];
            if wi <= 0.0 {
                continue;
            }
            pa += wi * p_ans[i][a];
            let v = wi * l_upd[i][a];
            if v > 0.0 {
                z += v;
                zl += v * v.log2();
            }
        }
        if pa > 0.0 && z > 0.0 {
            e += pa * (z.log2() - zl / z);
        }
    }
    e
}

fn count_groups(qs: &[Question], hist: &[(usize, Option<usize>)], num_groups: usize) -> [usize; MAX_GROUPS] {
    let mut gc = [0usize; MAX_GROUPS];
    let _ = num_groups;
    for &(q, a) in hist {
        if a.is_some() {
            gc[qs[q].group] += 1;
        }
    }
    gc
}

fn posterior(
    objs: &[Object],
    qs: &[Question],
    hist: &[(usize, Option<usize>)],
    out: &[usize],
    num_groups: usize,
) -> (Vec<f64>, f64) {
    // Önceden her geçmiş adımı için (soru, cevap, sönüm katsayısı) hesapla — sıfır HashMap!
    let mut gc = [0usize; MAX_GROUPS];
    let _ = num_groups;
    let mut steps: Vec<(usize, usize, f64)> = Vec::with_capacity(hist.len());
    for &(q, a) in hist {
        if let Some(ans) = a {
            let g = qs[q].group;
            let k = gc[g];
            steps.push((q, ans, damp(k)));
            gc[g] += 1;
        }
    }

    let mut out_mask = vec![false; objs.len()];
    for &idx in out {
        if idx < out_mask.len() {
            out_mask[idx] = true;
        }
    }

    let mut logs = vec![f64::NEG_INFINITY; objs.len()];
    let mut max_log = f64::NEG_INFINITY;
    for (i, o) in objs.iter().enumerate() {
        if out_mask[i] {
            continue;
        }
        let mut s = o.prior().ln();
        for &(q, ans, d) in &steps {
            s += d * o.log_table[q][ans];
        }
        logs[i] = s;
        if s > max_log {
            max_log = s;
        }
    }

    let mut p = vec![0.0; objs.len()];
    let mut sum = 0.0;
    for (i, &l) in logs.iter().enumerate() {
        if l.is_finite() {
            let v = (l - max_log).exp();
            p[i] = v;
            sum += v;
        }
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in &mut p {
            *v *= inv;
        }
    }
    // Ortalama adım başına log-olabilirlik (çelişki tespiti için).
    let avg_ll = if steps.is_empty() || !max_log.is_finite() {
        0.0
    } else {
        max_log / steps.len() as f64
    };
    (p, avg_ll)
}

struct NextChoice {
    q: usize,
    ig: f64,
    #[allow(dead_code)]
    score: f64,
}

fn next_question(
    objs: &[Object],
    p: &[f64],
    qs: &[Question],
    hist: &[(usize, Option<usize>)],
    num_groups: usize,
) -> Option<NextChoice> {
    let mut answered = vec![false; qs.len()];
    for &(q, _) in hist {
        answered[q] = true;
    }

    // Aktif adayları olasılığa göre sırala ve kütle >= 0.996 olacak kadarını tut.
    let mut top: Vec<usize> = (0..objs.len()).filter(|&i| p[i] > 1e-9).collect();
    if top.len() <= 1 {
        return None;
    }
    top.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
    let (mut mass, mut k) = (0.0, 0);
    while k < top.len() && mass < 0.996 {
        mass += p[top[k]];
        k += 1;
    }
    let keep = k.max(24).min(top.len()).min(360);
    top.truncate(keep);

    let total: f64 = top.iter().map(|&i| p[i]).sum();
    if total <= 0.0 {
        return None;
    }
    let w: Vec<f64> = top.iter().map(|&i| p[i] / total).collect();
    let h0 = entropy(&w);
    if h0 < 1e-6 {
        return None;
    }

    let gc = count_groups(qs, hist, num_groups);
    let asked_count = hist.len();
    // İlk iki soruda aşırı dar / niş soru yerine daha geniş ve doğal soruları hafifçe öne çıkar.
    let early = asked_count < 2;
    let top2_dom = w.len() >= 2 && w[0] + w[1] > 0.72;

    // 1. AŞAMA: Tüm soruları TEK tekrar kullanılabilir tamponla (sıfır iç döngü bellek ayırma!) tara.
    let mut p_buf: Vec<[f64; 5]> = vec![[0.0; 5]; top.len()];
    let mut l_buf: Vec<[f64; 5]> = vec![[0.0; 5]; top.len()];
    let mut first: Vec<(f64, f64, usize)> = Vec::with_capacity(qs.len().saturating_sub(hist.len()));

    for q in 0..qs.len() {
        if answered[q] {
            continue;
        }
        let used = gc[qs[q].group];
        let pow = damp(used);

        let mut min_p0 = 1.0f64;
        let mut max_p0 = 0.0f64;
        for (idx, &oi) in top.iter().enumerate() {
            let t = objs[oi].table[q];
            let p0 = t[0];
            if p0 < min_p0 {
                min_p0 = p0;
            }
            if p0 > max_p0 {
                max_p0 = p0;
            }
            p_buf[idx] = t;
            if used != 0 {
                l_buf[idx] = damped_dist(t, pow);
            }
        }

        // Tüm kalan adaylar bu soruda neredeyse aynı cevabı veriyorsa zaman kaybetme.
        if (max_p0 - min_p0) < 0.03 {
            continue;
        }

        let e1 = if used == 0 {
            expected_rem_entropy(&w, &p_buf)
        } else {
            expected_rem_entropy_split(&w, &p_buf, &l_buf)
        };
        let ig = (h0 - e1).max(0.0);

        // Netlik bonusu: IG neredeyse eşitse daha objektif ve kolay cevaplanan soruyu seç.
        let mut adj_e1 = e1 - qs[q].clarity.tie_bonus();

        // İlk iki soruda, en yüksek ayırt ediciliğe sahip GENİŞ kategori sorularını hafifçe ödüllendir.
        if early && qs[q].clarity == Clarity::High {
            adj_e1 -= 0.04;
        }

        // Top-2 odaklanma: İki aday yarışın %72'sinden fazlasını domine ediyorsa, onları direkt ayıran soruya ekstra değer ver.
        if top2_dom {
            let pair_sum = w[0] + w[1];
            let wp = [w[0] / pair_sum, w[1] / pair_sum];
            let dp = if used == 0 {
                [p_buf[0], p_buf[1]]
            } else {
                [l_buf[0], l_buf[1]]
            };
            let pair_e = expected_rem_entropy(&wp, &dp);
            let pair_h = entropy(&wp);
            let pair_ig = (pair_h - pair_e).max(0.0);
            adj_e1 -= 0.25 * pair_ig;
        }

        first.push((adj_e1, ig, q));
    }

    if first.is_empty() {
        return None;
    }
    first.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Eğer tek soru kaldıysa veya tek soru zaten neredeyse tüm belirsizliği bitiriyorsa hemen dön.
    if first.len() == 1 || first[0].1 >= h0 - 0.02 {
        return Some(NextChoice {
            q: first[0].2,
            ig: first[0].1,
            score: first[0].0,
        });
    }

    // 2. AŞAMA: 2 Adımlı İleri Görüş (Expectimax) — yalnızca en iyi havuz için tabloları BİR KEZ hesapla!
    let pool_len = first.len().min(24);
    let cand_len = first.len().min(8);
    // İleri görüş için en yüksek olasılıklı alt küme (hız + odak dengesi).
    let la_len = top.len().min(128);
    let la_total: f64 = w[..la_len].iter().sum();
    let la_inv = if la_total > 0.0 { 1.0 / la_total } else { 1.0 };
    let la_w: Vec<f64> = w[..la_len].iter().map(|&x| x * la_inv).collect();

    struct PoolItem {
        group: usize,
        p_ans: Vec<[f64; 5]>,
        l_upd: Vec<[f64; 5]>,
        l_extra: Vec<[f64; 5]>,
    }

    let mut pool: Vec<PoolItem> = Vec::with_capacity(pool_len);
    for pi in 0..pool_len {
        let q = first[pi].2;
        let g = qs[q].group;
        let used = gc[g];
        let pow = damp(used);
        let pow_extra = damp(used + 1);
        let mut p_ans = Vec::with_capacity(la_len);
        let mut l_upd = Vec::with_capacity(la_len);
        let mut l_extra = Vec::with_capacity(la_len);
        for &oi in &top[..la_len] {
            let t = objs[oi].table[q];
            p_ans.push(t);
            l_upd.push(if used == 0 { t } else { damped_dist(t, pow) });
            l_extra.push(damped_dist(t, pow_extra));
        }
        pool.push(PoolItem {
            group: g,
            p_ans,
            l_upd,
            l_extra,
        });
    }

    let mut best: Option<NextChoice> = None;
    let mut b_buf = vec![0.0f64; la_len];

    for ci in 0..cand_len {
        let (adj_e1, ig1, q1) = first[ci];
        let c1 = &pool[ci];
        let g1 = c1.group;
        let mut e2 = 0.0;

        for a in 0..5 {
            let mut pa = 0.0;
            let mut z = 0.0;
            for i in 0..la_len {
                let wi = la_w[i];
                pa += wi * c1.p_ans[i][a];
                let v = wi * c1.l_upd[i][a];
                b_buf[i] = v;
                z += v;
            }
            if pa <= 1e-6 || z <= 0.0 {
                continue;
            }
            let inv = 1.0 / z;
            for v in &mut b_buf {
                *v *= inv;
            }

            let hb = entropy(&b_buf);
            if hb < 0.05 {
                continue;
            }
            let mut min_e = hb;
            for pi in 0..pool_len {
                if pi == ci {
                    continue;
                }
                let cp = &pool[pi];
                let l_ref = if cp.group == g1 { &cp.l_extra } else { &cp.l_upd };
                let e = expected_rem_entropy_split(&b_buf, &cp.p_ans, l_ref);
                if e < min_e {
                    min_e = e;
                }
            }
            e2 += pa * min_e;
        }

        let score = e2 + 0.30 * adj_e1 - 0.5 * qs[q1].clarity.tie_bonus();
        if best.as_ref().map_or(true, |b| score < b.score) {
            best = Some(NextChoice {
                q: q1,
                ig: ig1,
                score,
            });
        }
    }

    best
}

// Tahmin zamanı mı? Yüksek güven, rakibe büyük fark, ya da ayırt edici soru kalmaması.
fn should_guess(p: &[f64], best: usize, asked: usize, wait: usize, best_ig: f64) -> bool {
    if asked < wait {
        return false;
    }
    let bp = p[best];
    let second = p
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != best)
        .map(|(_, &x)| x)
        .fold(0.0, f64::max);

    // Çok erken ve kesin (ör. nadir kombinasyonla 3. soruda %88+)
    if asked >= 3 && bp >= 0.88 {
        return true;
    }
    // Klasik hızlı tahmin: yüksek olasılık
    if asked >= 4 && bp >= 0.72 {
        return true;
    }
    // Rakibe büyük fark + hâlâ ayırıcı süper soru yoksa beklemeden bil!
    if asked >= 4 && bp >= 0.48 && bp >= 3.2 * second && best_ig < 0.48 {
        return true;
    }
    // İkiz/benzer nesneler: artık hiçbir soru ciddi bilgi kazandırmıyorsa en güçlü tahmini yap.
    if asked >= 5 && bp >= 0.42 && best_ig < 0.08 {
        return true;
    }
    if asked >= 6 && bp >= 0.34 && bp >= 2.2 * second && best_ig < 0.14 {
        return true;
    }
    false
}

fn best_of(p: &[f64]) -> usize {
    (0..p.len()).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap()
}

fn top_k(p: &[f64], k: usize) -> Vec<(usize, f64)> {
    let mut v: Vec<(usize, f64)> = p.iter().copied().enumerate().filter(|x| x.1 > 0.0).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(k);
    v
}

// Türkçe büyük/küçük harf dönüşümü: İ -> i, I -> ı
fn lower(s: &str) -> String {
    s.replace('İ', "i").replace('I', "ı").to_lowercase()
}

fn ask(prompt: &str) -> String {
    print!("{prompt} ");
    io::stdout().flush().ok();
    let mut s = String::new();
    if io::stdin().lock().read_line(&mut s).unwrap_or(0) == 0 {
        std::process::exit(0);
    }
    s.trim().to_string()
}

fn add_object(objs: &mut Vec<Object>, name: &str, qs: &[Question]) -> usize {
    let target = lower(name);
    if let Some(i) = objs.iter().position(|o| lower(&o.name) == target) {
        return i;
    }
    let mut obj = Object {
        name: name.into(),
        base: vec![None; qs.len()],
        seen: vec![(0.0, 0.0); qs.len()],
        games: 0.0,
        fresh: true,
        table: Vec::new(),
        log_table: Vec::new(),
    };
    obj.rebuild_tables(qs);
    objs.push(obj);
    objs.len() - 1
}

// Evrensel, çelişkisiz üst-kategori çıkarımları: yalnızca nesnede açıkça belirtilmemişse eklenir.
fn apply_implications(tags: &mut HashMap<String, f64>) {
    let rules: &[(&str, &[(&str, f64)])] = &[
        ("memeli", &[("hayvan", 1.0), ("canli", 1.0), ("omurgali", 1.0), ("sicak_kan", 1.0)]),
        ("kus", &[("hayvan", 1.0), ("canli", 1.0), ("omurgali", 1.0), ("tuy", 1.0), ("yumurta", 1.0), ("gaga", 1.0)]),
        ("balik", &[("hayvan", 1.0), ("canli", 1.0), ("omurgali", 1.0), ("suda", 1.0), ("yuzer", 1.0)]),
        ("surungen", &[("hayvan", 1.0), ("canli", 1.0), ("omurgali", 1.0)]),
        ("amfibi", &[("hayvan", 1.0), ("canli", 1.0), ("omurgali", 1.0)]),
        ("bocek", &[("hayvan", 1.0), ("canli", 1.0), ("kucuk_canli", 1.0), ("yapim", -1.0)]),
        ("hayvan", &[("canli", 1.0), ("dogal", 1.0), ("hareket", 1.0), ("yapim", -1.0)]),
        ("bitki", &[("canli", 1.0), ("dogal", 1.0), ("yapim", -1.0), ("hayvan", -1.0)]),
        ("agac", &[("bitki", 1.0), ("canli", 1.0), ("dogal", 1.0), ("dis", 1.0), ("ahsap", 1.0), ("yapim", -1.0)]),
        ("cicek", &[("bitki", 1.0), ("canli", 1.0), ("dogal", 1.0), ("susle", 0.65), ("yapim", -1.0)]),
        ("meyve", &[("yenir", 1.0), ("dogal", 1.0), ("bitki_urun", 1.0), ("yapim", -1.0)]),
        ("sebze", &[("yenir", 1.0), ("dogal", 1.0), ("bitki_urun", 1.0), ("yapim", -1.0)]),
        ("icecek", &[("icilir", 1.0), ("sivi", 1.0), ("yenir", 0.25)]),
        ("tatli", &[("yenir", 1.0), ("tat", 1.0)]),
        ("tasit", &[("yapim", 1.0), ("ulasim", 1.0), ("hareket", 1.0)]),
        ("yapi", &[("yapim", 1.0), ("dis", 1.0), ("sabit", 1.0)]),
        ("muzikalet", &[("yapim", 1.0), ("ses", 1.0), ("muzik", 1.0)]),
        ("giysi", &[("yapim", 1.0), ("giy", 1.0)]),
        ("ayakkabi", &[("yapim", 1.0), ("giy", 1.0)]),
        ("kirtasiye", &[("yapim", 1.0), ("okul", 0.9), ("ofis", 0.9)]),
        ("spor_esya", &[("yapim", 1.0), ("spor", 1.0)]),
        ("oyuncak", &[("yapim", 1.0), ("oyun", 1.0)]),
        ("uzay", &[("dogal", 1.0), ("dis", 1.0), ("yapim", -1.0)]),
        ("dogaolay", &[("dogal", 1.0), ("dis", 1.0), ("yapim", -1.0)]),
        ("yer_doga", &[("dogal", 1.0), ("dis", 1.0), ("sabit", 1.0), ("yapim", -1.0)]),
        ("elek", &[("yapim", 1.0)]),
    ];

    // İki tur çalıştır ki zincirleme çıkarımlar (ör. memeli -> hayvan -> canli) eksiksiz dolsun.
    for _ in 0..2 {
        let mut to_add: Vec<(&str, f64)> = Vec::new();
        for &(trigger, adds) in rules {
            if tags.get(trigger).copied().unwrap_or(-1.0) >= 0.8 {
                for &(k, v) in adds {
                    if !tags.contains_key(k) {
                        to_add.push((k, v));
                    }
                }
            }
        }
        if to_add.is_empty() {
            break;
        }
        for (k, v) in to_add {
            tags.entry(k.to_string()).or_insert(v);
        }
    }
}

fn load() -> (Vec<Question>, Vec<Object>, usize) {
    let mut group_map: HashMap<String, usize> = HashMap::new();
    let mut qs: Vec<Question> = Vec::new();

    for raw in include_str!("../sorular.txt").lines() {
        let l = raw.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = l.split('|').collect();
        if f.len() != 3 && f.len() != 4 {
            continue;
        }
        let gname = f[2].trim().to_string();
        let next_id = group_map.len();
        let gid = *group_map.entry(gname.clone()).or_insert(next_id);
        assert!(gid < MAX_GROUPS, "Çok fazla soru grubu! MAX_GROUPS artırılmalı.");
        let clarity = if f.len() == 4 {
            Clarity::from_str(f[3])
        } else {
            Clarity::Medium
        };
        qs.push(Question {
            id: f[0].trim().into(),
            text: f[1].trim().into(),
            group_name: gname,
            group: gid,
            clarity,
        });
    }
    let num_groups = group_map.len();

    // Boyut ölçeği:
    // 0: cebe sığar (çok küçük), 1: elde tutulur, 2: mikrodalgaya/çantaya sığar,
    // 3: insan/mobilya boyu, 4: dev (ağaç, araç, bina, fil, doğa harikası, gök cismi)
    let size: HashMap<&str, [f64; 5]> = HashMap::from([
        ("cep", [1.0, -0.55, -1.0, -1.0, -1.0]),
        ("el", [1.0, 1.0, 0.25, -0.95, -1.0]),
        ("mikro", [1.0, 1.0, 0.90, -1.0, -1.0]),
        ("tasi", [1.0, 1.0, 1.0, 0.15, -1.0]),
        ("boy", [-1.0, -1.0, -1.0, 0.10, 1.0]),
        ("dev", [-1.0, -1.0, -1.0, -0.65, 0.90]),
    ]);

    let mut objs: Vec<Object> = Vec::new();
    for raw in include_str!("../nesneler.txt").lines() {
        let l = raw.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = l.split('|').collect();
        if f.len() != 3 {
            continue;
        }
        let s: usize = match f[1].trim().parse().ok().filter(|s| *s < 5) {
            Some(v) => v,
            None => continue,
        };
        let mut tags: HashMap<String, f64> = HashMap::new();
        for tok in f[2].split_whitespace() {
            let (key, val) = if let Some(rest) = tok.strip_prefix('!') {
                (rest, -1.0)
            } else if let Some(rest) = tok.strip_suffix('+') {
                (rest, 0.65)
            } else if let Some(rest) = tok.strip_suffix('~') {
                (rest, 0.20)
            } else if let Some(rest) = tok.strip_suffix('-') {
                (rest, -0.45)
            } else {
                (tok, 1.0)
            };
            tags.insert(key.to_string(), val);
        }
        apply_implications(&mut tags);

        let base = qs
            .iter()
            .map(|q| {
                let id = q.id.as_str();
                Some(
                    tags.get(id)
                        .copied()
                        .or_else(|| size.get(id).map(|v| v[s]))
                        .unwrap_or_else(|| q.clarity.missing_default()),
                )
            })
            .collect();

        objs.push(Object {
            name: f[0].trim().into(),
            base,
            seen: vec![(0.0, 0.0); qs.len()],
            games: 0.0,
            fresh: false,
            table: Vec::new(),
            log_table: Vec::new(),
        });
    }

    // Öğrenilen oyun kayıtlarını yükle.
    for line in std::fs::read_to_string(SAVE).unwrap_or_default().lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 4 {
            continue;
        }
        let i = add_object(&mut objs, f[0], &qs);
        let (a, b) = (f[2].parse().unwrap_or(0.0), f[3].parse().unwrap_or(0.0));
        if f[1] == "#" {
            objs[i].games = a;
        } else if let Some(q) = qs.iter().position(|q| q.id == f[1]) {
            objs[i].seen[q] = (a, b);
        }
    }

    for o in &mut objs {
        o.rebuild_tables(&qs);
    }

    (qs, objs, num_groups)
}

fn save(qs: &[Question], objs: &[Object]) -> io::Result<()> {
    let mut out = String::new();
    for o in objs.iter().filter(|o| o.games > 0.0) {
        out += &format!("{}\t#\t{}\t0\n", o.name, o.games);
        for (q, (sum, n)) in o.seen.iter().enumerate().filter(|(_, s)| s.1 > 0.0) {
            out += &format!("{}\t{}\t{}\t{}\n", o.name, qs[q].id, sum, n);
        }
    }
    let tmp = format!("{SAVE}.tmp");
    std::fs::write(&tmp, out)?;
    std::fs::rename(&tmp, SAVE)
}

fn play_round(qs: &[Question], objs: &mut Vec<Object>, num_groups: usize) -> bool {
    println!(
        "\nAklında bir nesne, canlı, yiyecek, araç veya doğa unsuru tut. {} nesne biliyorum!",
        objs.len()
    );
    println!(
        "1 Evet  2 Genellikle  3 Herhalde  4 Bilmiyorum  5 Herhalde değil  6 Hayır  |  g Geri al  d Durum  q Çık"
    );

    let mut hist: Vec<(usize, Option<usize>)> = Vec::new();
    let mut out: Vec<usize> = Vec::new();
    let mut limit = 22usize;
    let mut wait = 0usize;
    let mut warned_conflict = false;

    let found = loop {
        let (p, avg_ll) = posterior(objs, qs, &hist, &out, num_groups);
        let best = best_of(&p);
        let next = next_question(objs, &p, qs, &hist, num_groups);
        let best_ig = next.as_ref().map_or(0.0, |c| c.ig);

        // Kullanıcı cevaplarında olağandışı çelişki varsa nazikçe uyar (oyun akışını bozmadan).
        if !warned_conflict && hist.len() >= 6 && avg_ll < -1.85 {
            println!("  (Bazı cevapların birbiriyle çelişkili görünüyor; yine de yakalamaya çalışıyorum!)");
            warned_conflict = true;
        }

        match next {
            Some(ref choice)
                if !should_guess(&p, best, hist.len(), wait, best_ig) && hist.len() < limit =>
            {
                let a = ask(&format!("\n{}. {}", hist.len() + 1, qs[choice.q].text));
                match lower(&a).as_str() {
                    "q" | "cik" | "çık" => return false,
                    "g" | "geri" => {
                        hist.pop();
                        out.clear();
                        limit = 22;
                        wait = 0;
                        warned_conflict = false;
                    }
                    "d" | "durum" | "t" => {
                        let top3 = top_k(&p, 3);
                        println!("  Şu anki en güçlü tahminlerim:");
                        for (idx, prob) in top3 {
                            println!("   • {} (%{:.1})", objs[idx].name, prob * 100.0);
                        }
                    }
                    "1" | "e" | "evet" => hist.push((choice.q, Some(0))),
                    "2" => hist.push((choice.q, Some(1))),
                    "3" => hist.push((choice.q, Some(2))),
                    "4" | "b" | "bilmiyorum" => hist.push((choice.q, None)),
                    "5" => hist.push((choice.q, Some(3))),
                    "6" | "h" | "hayir" | "hayır" => hist.push((choice.q, Some(4))),
                    _ => println!("1-6 arası sayı, g (geri), d (durum) ya da q (çık) yaz."),
                }
            }
            _ => {
                let conf = p[best] * 100.0;
                let yes = loop {
                    match lower(&ask(&format!(
                        "\nAklındaki nesne: {} (%{:.0} eminim). Doğru mu? (e/h)",
                        objs[best].name, conf
                    )))
                    .as_str()
                    {
                        "e" | "evet" => break true,
                        "h" | "hayir" | "hayır" => break false,
                        "g" | "geri" => {
                            hist.pop();
                            break false;
                        }
                        "q" | "cik" | "çık" => return false,
                        _ => println!("e ya da h yaz."),
                    }
                };
                if yes {
                    println!(
                        "Bildim! ({} soruda yakaladım.)",
                        hist.len()
                    );
                    break best;
                }
                out.push(best);
                if out.len() >= MAX_WRONG_GUESSES {
                    let name = ask("Bu sefer beni yendin! Aklındaki neydi?").replace('\t', " ");
                    if name.is_empty() {
                        return true;
                    }
                    break add_object(objs, &name, qs);
                }
                limit = hist.len() + 6;
                wait = hist.len() + 2;
            }
        }
    };

    for &(q, a) in &hist {
        if let Some(a) = a {
            objs[found].seen[q].0 += VALS[a];
            objs[found].seen[q].1 += 1.0;
        }
    }
    objs[found].games += 1.0;
    objs[found].rebuild_tables(qs);

    match save(qs, objs) {
        Ok(()) => println!("Bu oyunu hafızama yazdım."),
        Err(e) => println!("Kaydedemedim: {e}"),
    }
    true
}

fn main() {
    let (qs, mut objs, num_groups) = load();
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--check") {
        audit_dataset(&qs, &objs);
        return;
    }
    if args.iter().any(|a| a == "--test") {
        simulate(&qs, &objs, num_groups);
        return;
    }

    loop {
        if !play_round(&qs, &mut objs, num_groups) {
            break;
        }
        match lower(&ask("\nTekrar oynayalım mı? (e/h)")).as_str() {
            "e" | "evet" => continue,
            _ => break,
        }
    }
}

// --check: Veri setindeki yinelenen adları, tanımsız etiketleri, ikiz çakışmalarını ve zayıf/oyunbozan soruları denetler.
fn audit_dataset(qs: &[Question], objs: &[Object]) {
    println!("=== VERİ SETİ DENETİMİ ===");
    println!("Toplam soru: {} | Toplam nesne: {}", qs.len(), objs.len());

    let qids: HashSet<&str> = qs.iter().map(|q| q.id.as_str()).collect();

    // 1. Yinelenen soru kimliği
    let mut seen_q: HashSet<&str> = HashSet::new();
    let mut dup_q = 0;
    for q in qs {
        if !seen_q.insert(q.id.as_str()) {
            println!("  [HATA] Yinelenen soru id: {}", q.id);
            dup_q += 1;
        }
    }

    // 2. Yinelenen nesne adı
    let mut seen_o: HashSet<String> = HashSet::new();
    let mut dup_o = 0;
    for o in objs {
        let key = lower(&o.name);
        if !seen_o.insert(key) {
            println!("  [HATA] Yinelenen nesne: {}", o.name);
            dup_o += 1;
        }
    }

    // 3. nesneler.txt içinde tanımsız etiketler
    let size_ids: HashSet<&str> = ["cep", "el", "mikro", "tasi", "boy", "dev"].into();
    let implied_helper: HashSet<&str> = [
        "omurgali", "sicak_kan", "tuy", "yumurta", "gaga", "bitki_urun", "yapim", "dogal",
        "canli", "hayvan", "bitki", "suda", "yuzer", "hareket", "kucuk_canli", "dis", "ahsap",
        "susle", "yenir", "icilir", "sivi", "tat", "ulasim", "sabit", "ses", "muzik", "giy",
        "okul", "ofis", "spor", "oyun", "tasit", "spor_esya", "giysi", "yer_doga", "icecek",
        "oyuncak", "ayakkabi", "amfibi",
    ]
    .into();
    let mut unknown_tags: HashMap<String, usize> = HashMap::new();
    for raw in include_str!("../nesneler.txt").lines() {
        let l = raw.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = l.split('|').collect();
        if f.len() != 3 {
            println!("  [HATA] Bozuk satır: {l}");
            continue;
        }
        for tok in f[2].split_whitespace() {
            let key = tok
                .trim_start_matches('!')
                .trim_end_matches(&['+', '~', '-'][..]);
            if !qids.contains(key) && !size_ids.contains(key) {
                *unknown_tags.entry(key.to_string()).or_insert(0) += 1;
            }
        }
    }
    if !unknown_tags.is_empty() {
        let mut items: Vec<_> = unknown_tags
            .into_iter()
            .filter(|(k, _)| !implied_helper.contains(k.as_str()))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1));
        if !items.is_empty() {
            println!("  [UYARI] Tanımsız etiketler ({}):", items.len());
            for (k, c) in items.iter().take(25) {
                println!("    - {k}: {c} kez");
            }
        }
    }

    // 4. Soru kapsamı (oyunbozan çok dar veya işe yaramaz çok geniş sorular)
    let mut weak_qs = 0;
    for (qi, q) in qs.iter().enumerate() {
        let yes = objs.iter().filter(|o| o.base[qi].unwrap_or(-1.0) >= 0.6).count();
        let pct = 100.0 * yes as f64 / objs.len() as f64;
        if yes < 8 || pct > 88.0 {
            println!("  [SORU UYARI] {} ({}): {} nesne (%{:.1})", q.id, q.text, yes, pct);
            weak_qs += 1;
        }
    }

    // 5. İkiz / ayırt edilemeyen nesne çiftleri
    let mut identical_pairs = 0;
    let mut near_pairs: Vec<(f64, &str, &str)> = Vec::new();
    for i in 0..objs.len() {
        for j in (i + 1)..objs.len() {
            let mut diff_sq = 0.0;
            for q in 0..qs.len() {
                let d = objs[i].base[q].unwrap_or(0.0) - objs[j].base[q].unwrap_or(0.0);
                diff_sq += d * d;
            }
            if diff_sq < 1e-6 {
                println!("  [İKİZ] '{}' == '{}'", objs[i].name, objs[j].name);
                identical_pairs += 1;
            } else if diff_sq < 0.85 {
                near_pairs.push((diff_sq, &objs[i].name, &objs[j].name));
            }
        }
    }
    near_pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    if !near_pairs.is_empty() {
        println!("  [YAKIN ÇİFTLER] En yakın {} çift:", near_pairs.len().min(20));
        for (d, a, b) in near_pairs.iter().take(20) {
            println!("    - {a} <-> {b} (fark^2 = {d:.2})");
        }
    }

    // 6. Oyunbozan meta soru taraması (kelime sınırı ile)
    let banned = ["harf", "hece", "alfabe", "kelime", "telaffuz", "türkçe", "ingilizce", "fiyat", "lira", "tl", "yılında", "icad"];
    let mut meta_hits = 0;
    for q in qs {
        let lt = lower(&q.text);
        let words: Vec<&str> = lt
            .split(|c: char| !c.is_alphabetic())
            .filter(|w| !w.is_empty())
            .collect();
        for b in banned {
            if words.iter().any(|&w| w == b) {
                println!("  [OYUNBOZAN?] {}: {}", q.id, q.text);
                meta_hits += 1;
            }
        }
    }

    // Grup dağılımı
    let mut gcounts: HashMap<&str, usize> = HashMap::new();
    for q in qs {
        *gcounts.entry(q.group_name.as_str()).or_insert(0) += 1;
    }
    let mut gs: Vec<_> = gcounts.into_iter().collect();
    gs.sort_by(|a, b| b.1.cmp(&a.1));
    println!("Soru grupları: {:?}", gs);
    println!(
        "Özet: dup_q={dup_q}, dup_o={dup_o}, weak_qs={weak_qs}, identical_pairs={identical_pairs}, meta_hits={meta_hits}"
    );
}

// --test: Tüm nesnelerle kusursuz, gerçekçi hatalı ve ağır hatalı simülasyon + hız ölçümü.
fn play_sim(
    qs: &[Question],
    objs: &[Object],
    target: usize,
    noise_mode: u8,
    num_groups: usize,
) -> (bool, bool, usize, u128) {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ ((target as u64 + 1) * 0xBF58_476D_1CE4_E5B9);
    let mut rnd = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };

    let (mut hist, mut out, mut wait, mut limit) = (Vec::new(), Vec::new(), 0usize, 22usize);
    let mut think_us = 0u128;

    while out.len() < MAX_WRONG_GUESSES {
        let t0 = Instant::now();
        let (p, _) = posterior(objs, qs, &hist, &out, num_groups);
        let best = best_of(&p);
        let next = next_question(objs, &p, qs, &hist, num_groups);
        think_us += t0.elapsed().as_micros();

        let best_ig = next.as_ref().map_or(0.0, |c| c.ig);
        match next {
            Some(ref choice)
                if !should_guess(&p, best, hist.len(), wait, best_ig) && hist.len() < limit =>
            {
                let mut v = objs[target].value(choice.q);
                let mut known = true;
                if noise_mode == 1 {
                    let spread = match qs[choice.q].clarity {
                        Clarity::High => 0.45,
                        Clarity::Medium => 0.70,
                        Clarity::Soft => 0.95,
                    };
                    v += (rnd(1001) as f64 / 1000.0 - 0.5) * spread;
                    let r = rnd(100);
                    if r < 5 {
                        known = false;
                    } else if r < 8 {
                        let a = rnd(5) as usize;
                        hist.push((choice.q, Some(a)));
                        continue;
                    }
                } else if noise_mode == 2 {
                    v += (rnd(1001) as f64 / 1000.0 - 0.5) * 1.1;
                    let r = rnd(100);
                    if r < 10 {
                        known = false;
                    } else if r < 16 {
                        let a = rnd(5) as usize;
                        hist.push((choice.q, Some(a)));
                        continue;
                    }
                }
                let a = (0..5)
                    .min_by(|x, y| (VALS[*x] - v).abs().total_cmp(&(VALS[*y] - v).abs()))
                    .unwrap();
                hist.push((choice.q, known.then_some(a)));
            }
            _ => {
                if best == target {
                    return (out.is_empty(), true, hist.len(), think_us);
                }
                out.push(best);
                limit = hist.len() + 6;
                wait = hist.len() + 2;
            }
        }
    }
    (false, false, hist.len(), think_us)
}

fn simulate(qs: &[Question], objs: &[Object], num_groups: usize) {
    let targets: Vec<usize> = (0..objs.len()).collect();
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!(
        "Simülasyon başlıyor: {} nesne, {} soru, {} çekirdek",
        objs.len(),
        qs.len(),
        cores
    );

    for (label, mode) in [
        ("Kusursuz cevaplar", 0u8),
        ("Gerçekçi insan hataları", 1u8),
        ("Ağır gürültülü cevaplar", 2u8),
    ] {
        let t_all = Instant::now();
        let results: Vec<(bool, bool, usize, u128)> = std::thread::scope(|sc| {
            let jobs: Vec<_> = targets
                .chunks(targets.len() / cores + 1)
                .map(|c| {
                    sc.spawn(move || {
                        c.iter()
                            .map(|&t| play_sim(qs, objs, t, mode, num_groups))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
        });
        let n = results.len() as f64;
        let total_q: usize = results.iter().map(|r| r.2).sum();
        let total_us: u128 = results.iter().map(|r| r.3).sum();
        let first_ok = results.iter().filter(|r| r.0).count();
        let any_ok = results.iter().filter(|r| r.1).count();
        let mut qs_sorted: Vec<usize> = results.iter().map(|r| r.2).collect();
        qs_sorted.sort_unstable();
        let med = qs_sorted[qs_sorted.len() / 2];
        let p95 = qs_sorted[(qs_sorted.len() * 95) / 100];

        println!(
            "{label}: {} oyun | İlk tahmin %{:.1} | Toplam %{:.1} | Ort. {:.2} soru (medyan {med}, p95 {p95}) | Soru başı {:.2} ms | Süre {:.2} sn",
            results.len(),
            100.0 * first_ok as f64 / n,
            100.0 * any_ok as f64 / n,
            total_q as f64 / n,
            total_us as f64 / total_q.max(1) as f64 / 1000.0,
            t_all.elapsed().as_secs_f64()
        );
    }
}
