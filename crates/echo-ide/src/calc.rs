//! Blocks that only compute: numbers, truth, text and lists.

use std::cmp::Ordering;
use std::sync::Arc;

use echo_core::formula::Formula;

use crate::data::NM;
use crate::formula::U;
use crate::value::Value;

/// Values of the slots of a block, in the order of its wording.
#[derive(Clone, Copy)]
pub struct Args<'a>(pub &'a [Value]);

impl Args<'_> {
    /// Number in slot `i`.
    ///
    /// # Errors
    /// Fails for other values.
    pub fn num(&self, i: usize) -> Result<f64, String> {
        self.0[i].num()
    }

    /// Number in slot `i` that may differ from place to place.
    ///
    /// # Errors
    /// Fails for other values.
    pub fn field(&self, i: usize) -> Result<Arc<Formula>, String> {
        match &self.0[i] {
            Value::Field(f) => Ok(f.clone()),
            v => Ok(Arc::new(v.num()?.into())),
        }
    }

    /// The same for the inside of a thing: a formula of `x`, `y`, `z` and the wavelength.
    ///
    /// # Errors
    /// Fails for formulas of `u` and `v`.
    pub fn place(&self, i: usize) -> Result<Arc<Formula>, String> {
        let f = self.field(i)?;
        if f.uses(U) || f.uses(U + 1) {
            return Err(
                "u・v は「面」を作る式でだけ使えます。ここでは x・y・z から計算してください".into(),
            );
        }
        Ok(f)
    }

    /// The same without the wavelength.
    ///
    /// # Errors
    /// Fails for formulas of `u`, `v` and the wavelength.
    pub fn spot(&self, i: usize) -> Result<Arc<Formula>, String> {
        let f = self.place(i)?;
        if f.uses(NM) {
            return Err("ここでは波長（nm）は使えません".into());
        }
        Ok(f)
    }

    /// Three numbers from slot `i` on.
    ///
    /// # Errors
    /// Fails for other values.
    pub fn vec(&self, i: usize) -> Result<glam::DVec3, String> {
        Ok(glam::DVec3::new(
            self.num(i)?,
            self.num(i + 1)?,
            self.num(i + 2)?,
        ))
    }

    /// Text in slot `i`.
    pub fn text(&self, i: usize) -> String {
        self.0[i].text()
    }

    /// Truth value in slot `i`.
    pub fn truth(&self, i: usize) -> bool {
        self.0[i].truth()
    }

    /// Index in slot `i`, as the compiler wrote it.
    pub fn index(&self, i: usize) -> usize {
        self.0[i].num().map_or(0, |x| x as usize)
    }
}

fn finite(x: f64, why: &str) -> Result<f64, String> {
    x.is_finite().then_some(x).ok_or_else(|| why.into())
}

/// Value of a block that depends on its slots only, `None` for other blocks.
pub fn ask(op: &str, a: Args) -> Option<Result<Value, String>> {
    Some(eval(op, a).transpose()?.map_err(|e: String| e))
}

fn eval(op: &str, a: Args) -> Result<Option<Value>, String> {
    let chars = |i: usize| a.text(i).chars().collect::<Vec<_>>();
    let v = match op {
        "add" | "sub" | "mul" | "div" | "rem" | "pow" => {
            let (x, y) = (a.num(0)?, a.num(1)?);
            let r = match op {
                "add" => x + y,
                "sub" => x - y,
                "mul" => x * y,
                "div" | "rem" if y == 0.0 => return Err("0 では割れません".into()),
                "div" => x / y,
                "rem" => x.rem_euclid(y),
                _ => x.powf(y),
            };
            finite(
                r,
                "答えが数になりません（大きすぎるか、負の数の小数乗です）",
            )?
            .into()
        }
        "compare" => {
            let (x, y) = (&a.0[0], &a.0[2]);
            match a.text(1).as_str() {
                "eq" => x.same(y),
                "ne" => !x.same(y),
                "lt" => x.num()? < y.num()?,
                "le" => x.num()? <= y.num()?,
                "gt" => x.num()? > y.num()?,
                _ => x.num()? >= y.num()?,
            }
            .into()
        }
        "logic" => {
            let (x, y) = (a.truth(0), a.truth(2));
            match a.text(1).as_str() {
                "and" => x && y,
                "or" => x || y,
                _ => x != y,
            }
            .into()
        }
        "not" => (!a.truth(0)).into(),
        "truth" => (a.text(0) == "1").into(),
        "math" => {
            let x = a.num(1)?;
            let r = match a.text(0).as_str() {
                "sqrt" => x.sqrt(),
                "abs" => x.abs(),
                "neg" => -x,
                "sin" => x.to_radians().sin(),
                "cos" => x.to_radians().cos(),
                "tan" => x.to_radians().tan(),
                "asin" => x.asin().to_degrees(),
                "acos" => x.acos().to_degrees(),
                "atan" => x.atan().to_degrees(),
                "ln" => x.ln(),
                "log10" => x.log10(),
                "exp" => x.exp(),
                "floor" => x.floor(),
                "ceil" => x.ceil(),
                "sign" if x == 0.0 => 0.0,
                "sign" => x.signum(),
                _ => std::f64::consts::PI * x,
            };
            finite(r, "その数では計算できません")?.into()
        }
        "round" => {
            let k = 10.0_f64.powi(a.num(1)?.clamp(-15.0, 15.0) as i32);
            let x = a.num(0)?;
            let r = (x * k).round() / k;
            if r.is_finite() { r } else { x }.into()
        }
        "pick_max" => {
            let (x, y) = (a.num(0)?, a.num(1)?);
            if a.text(2) == "max" {
                x.max(y)
            } else {
                x.min(y)
            }
            .into()
        }
        "limit" => {
            let (lo, hi) = (a.num(1)?, a.num(2)?);
            a.num(0)?.max(lo.min(hi)).min(hi.max(lo)).into()
        }
        "remap" => {
            let (x, a0, a1, c, d) = (a.num(0)?, a.num(1)?, a.num(2)?, a.num(3)?, a.num(4)?);
            if a0 == a1 {
                return Err("元の範囲の幅が 0 です".into());
            }
            finite(c + (x - a0) / (a1 - a0) * (d - c), "答えが大きすぎます")?.into()
        }
        "choose" => a.0[if a.truth(0) { 1 } else { 2 }].clone(),
        "angle" => a.num(1)?.atan2(a.num(0)?).to_degrees().into(),
        "join" => {
            let t = a.text(0) + &a.text(1);
            if t.len() > 1 << 20 {
                return Err("文字が長すぎます".into());
            }
            t.into()
        }
        "text_len" => (chars(0).len() as f64).into(),
        "text_at" => at(&chars(0), a.num(1)?)
            .map_or(String::new(), |i| chars(0)[i].to_string())
            .into(),
        "text_part" => {
            let t = chars(0);
            let lo = a.num(1)?.round().max(1.0) as usize - 1;
            let hi = (a.num(2)?.round().max(0.0) as usize).min(t.len());
            t.get(lo..hi)
                .unwrap_or_default()
                .iter()
                .collect::<String>()
                .into()
        }
        "text_has" => a.text(0).contains(&a.text(1)).into(),
        "text_replace" => {
            let (from, to) = (a.text(1), a.text(2));
            if from.is_empty() {
                a.text(0)
            } else {
                a.text(0).replace(&from, &to)
            }
            .into()
        }
        "text_num" => a.num(0)?.into(),
        "text_is_num" => a.num(0).is_ok().into(),
        _ => return Ok(None),
    };
    Ok(Some(v))
}

/// Index of the `n`-th entry, counted from 1.
fn at<T>(list: &[T], n: f64) -> Option<usize> {
    let i = n.round();
    (i >= 1.0 && i <= list.len() as f64).then(|| i as usize - 1)
}

fn entry(list: &[Value], n: f64) -> Result<usize, String> {
    at(list, n).ok_or_else(|| format!("{} 番目はありません（長さは {}）", n.round(), list.len()))
}

/// Value of a block that reads a list; the slots after the list begin at 1.
pub fn ask_list(op: &str, list: &Arc<Vec<Value>>, a: Args) -> Result<Value, String> {
    Ok(match op {
        "list_get" => list[entry(list, a.num(1)?)?].clone(),
        "list_len" => (list.len() as f64).into(),
        "list_has" => list.iter().any(|v| v.same(&a.0[1])).into(),
        "list_find" => {
            let i = list.iter().position(|v| v.same(&a.0[1]));
            (i.map_or(0, |i| i + 1) as f64).into()
        }
        "list_sum" => {
            let v: Vec<f64> = list.iter().map(Value::num).collect::<Result<_, _>>()?;
            let sum: f64 = v.iter().sum();
            let what = a.text(1);
            if v.is_empty() && what != "sum" {
                return Err("リストが空です".into());
            }
            match what.as_str() {
                "sum" => sum,
                "mean" => sum / v.len() as f64,
                "max" => v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                _ => v.iter().copied().fold(f64::INFINITY, f64::min),
            }
            .into()
        }
        _ => Value::List(list.clone()),
    })
}

/// Longest list, so that a loop without an end does not eat the memory.
const LONGEST: usize = 1_000_000;

/// Changes a list; the slots after the list begin at 1.
pub fn act_list(op: &str, list: &mut Arc<Vec<Value>>, a: Args) -> Result<(), String> {
    if matches!(op, "list_add" | "list_insert") && list.len() >= LONGEST {
        return Err(format!("リストが長すぎます（{LONGEST} まで）"));
    }
    match op {
        "list_add" => Arc::make_mut(list).push(a.0[1].clone()),
        "list_insert" => {
            let n = a.num(1)?.round();
            if n < 1.0 || n > list.len() as f64 + 1.0 {
                return Err(format!(
                    "{n} 番目には差し込めません（長さは {}）",
                    list.len()
                ));
            }
            Arc::make_mut(list).insert(n as usize - 1, a.0[2].clone());
        }
        "list_set" => {
            let i = entry(list, a.num(1)?)?;
            Arc::make_mut(list)[i] = a.0[2].clone();
        }
        "list_remove" => {
            let i = entry(list, a.num(1)?)?;
            Arc::make_mut(list).remove(i);
        }
        "list_split" => {
            let (text, by) = (a.text(1), a.text(2));
            let parts: Vec<Value> = if by.is_empty() {
                text.chars().map(|c| c.to_string().into()).collect()
            } else {
                text.split(&by).map(Value::from).collect()
            };
            *list = Arc::new(parts);
        }
        "list_sort" => {
            let l = Arc::make_mut(list);
            let numbers = l.iter().all(|v| v.num().is_ok());
            l.sort_by(|x, y| {
                if numbers {
                    let key = |v: &Value| v.num().unwrap_or(0.0);
                    key(x).partial_cmp(&key(y)).unwrap_or(Ordering::Equal)
                } else {
                    x.text().cmp(&y.text())
                }
            });
            if a.text(1) == "down" {
                l.reverse();
            }
        }
        _ => *list = Arc::default(),
    }
    Ok(())
}
