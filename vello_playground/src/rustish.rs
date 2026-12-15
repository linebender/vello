// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Accepts common Rust syntax in playground scripts by rewriting it into Rhai.
//!
//! Every rewrite only replaces ASCII bytes with other ASCII bytes or spaces, so the rewritten
//! source has the same lines and columns as the original, and positions in Rhai's error messages
//! still point into the user's code.
//!
//! The rewrites are:
//!
//! - `mut` is removed, as in `let mut x` and `&mut ctx`.
//! - A unary `&` is removed, as in `fill(&draw)`.
//! - Type annotations on `let`, `const`, function parameters, closure parameters and function
//!   return types are removed, together with generic parameters on functions.
//! - Tuple expressions such as `(1.0, 2.0)` become arrays, which the playground API accepts
//!   wherever kurbo accepts a tuple.
//! - Numeric suffixes such as `1.0_f64` or `3u8` are removed.
//! - Numeric casts such as `i as f64` become calls such as `i.f64()`, which the playground
//!   provides with the semantics of `as`.
//! - The `!` of the macros the playground provides as functions (`println!`, `format!`, ...) is
//!   removed, and `vec![..]` becomes an array.
//! - `for (i, item) in items.iter().enumerate()` becomes `for (item, i) in items.iter()`,
//!   because Rhai's `for (item, index)` puts the index second.
//! - Calls of associated functions such as `Rect::new(..)` become calls of global functions
//!   such as `Rect__new(..)`; see [`NAMESPACE_SEPARATOR`].

/// Replaces `::` in calls of associated functions, which the playground registers as global
/// functions named, for example, `Rect__new`.
pub(crate) const NAMESPACE_SEPARATOR: &str = "__";

/// Macros that the playground provides as functions with the same name.
const MACROS: &[&str] = &[
    "assert", "dbg", "eprint", "eprintln", "format", "panic", "print", "println",
];

/// Rhai keywords after which an expression, rather than an operator, is expected.
const EXPRESSION_KEYWORDS: &[&str] = &[
    "return", "in", "if", "while", "let", "const", "else", "throw", "loop", "do", "until",
];

const NUMERIC_SUFFIXES: &[&str] = &[
    "f32", "f64", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128",
    "usize",
];

const PUNCTUATION: &[&str] = &[
    "..=", "::", "->", "=>", "==", "!=", "<=", ">=", "&&", "||", "..", "+=", "-=", "*=", "/=",
    "%=", "&=", "|=", "^=", "**",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Ident,
    Number,
    Str,
    Punct,
}

#[derive(Clone, Copy, Debug)]
struct Token {
    kind: Kind,
    start: usize,
    end: usize,
}

struct Tokens<'a> {
    src: &'a str,
    tokens: Vec<Token>,
    /// Byte ranges of numeric suffixes, which are not part of any token.
    suffixes: Vec<(usize, usize)>,
}

impl Tokens<'_> {
    fn text(&self, i: usize) -> &str {
        let t = self.tokens[i];
        &self.src[t.start..t.end]
    }

    fn is(&self, i: usize, text: &str) -> bool {
        i < self.tokens.len() && self.text(i) == text
    }

    fn is_ident(&self, i: usize) -> bool {
        i < self.tokens.len() && self.tokens[i].kind == Kind::Ident
    }

    /// Whether an expression, rather than an operator, is expected after token `i`, or at the
    /// start of the source if `i` is `None`.
    fn expects_operand_after(&self, i: Option<usize>) -> bool {
        let Some(i) = i else {
            return true;
        };
        match self.tokens[i].kind {
            Kind::Number | Kind::Str => false,
            Kind::Ident => EXPRESSION_KEYWORDS.contains(&self.text(i)),
            Kind::Punct => !matches!(self.text(i), ")" | "]"),
        }
    }

    /// Returns the index of the token that closes the bracket opened at `open`, or the number of
    /// tokens if it is never closed.
    fn matching_close(&self, open: usize) -> usize {
        let mut depth = 0_usize;
        for i in open..self.tokens.len() {
            match self.text(i) {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => {
                    depth -= 1;
                    if depth == 0 {
                        return i;
                    }
                }
                _ => {}
            }
        }
        self.tokens.len()
    }

    /// Returns the index of the first token from `from` that is one of `stops` and is not nested
    /// inside brackets or angle brackets opened after `from`.
    fn find_unnested(&self, from: usize, stops: &[&str]) -> usize {
        let mut depth = 0_usize;
        let mut i = from;
        while i < self.tokens.len() {
            let text = self.text(i);
            if depth == 0 && stops.contains(&text) {
                return i;
            }
            match text {
                "(" | "[" | "{" | "<" => depth += 1,
                ")" | "]" | "}" | ">" => {
                    if depth == 0 {
                        return i;
                    }
                    depth -= 1;
                }
                _ => {}
            }
            i += 1;
        }
        i
    }
}

fn tokenize(src: &str) -> Tokens<'_> {
    let bytes = src.as_bytes();
    let mut tokens = Vec::new();
    let mut suffixes = Vec::new();
    let mut i = 0;
    let is_ident_start = |b: u8| b.is_ascii_alphabetic() || b == b'_';
    let is_ident_continue = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    while i < bytes.len() {
        let b = bytes[i];
        let start = i;
        if b.is_ascii_whitespace() {
            i += 1;
        } else if bytes[i..].starts_with(b"//") {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if bytes[i..].starts_with(b"/*") {
            let mut depth = 0;
            while i < bytes.len() {
                if bytes[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if bytes[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
        } else if b == b'"' || b == b'`' {
            i += 1;
            while i < bytes.len() && bytes[i] != b {
                i += if bytes[i] == b'\\' { 2 } else { 1 };
            }
            i = (i + 1).min(bytes.len());
            tokens.push(Token {
                kind: Kind::Str,
                start,
                end: i,
            });
        } else if b == b'\'' && is_char_literal(&bytes[i..]) {
            i += 1;
            while i < bytes.len() && bytes[i] != b'\'' {
                i += if bytes[i] == b'\\' { 2 } else { 1 };
            }
            i = (i + 1).min(bytes.len());
            tokens.push(Token {
                kind: Kind::Str,
                start,
                end: i,
            });
        } else if b.is_ascii_digit() {
            let hex = bytes[i..].starts_with(b"0x") || bytes[i..].starts_with(b"0X");
            if hex {
                i += 2;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
            } else {
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                // `1.5` and `1.` are floats, but `1..2` is a range and `1.max(2)` a method call.
                if i < bytes.len()
                    && bytes[i] == b'.'
                    && bytes
                        .get(i + 1)
                        .is_none_or(|&n| n != b'.' && !is_ident_start(n))
                {
                    i += 1;
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                }
                if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                    let mut j = i + 1;
                    if j < bytes.len() && matches!(bytes[j], b'+' | b'-') {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j].is_ascii_digit() {
                        i = j;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                }
            }
            let mut end = i;
            while bytes[end - 1] == b'_' {
                end -= 1;
            }
            let mut suffix_end = end;
            while suffix_end < bytes.len() && is_ident_continue(bytes[suffix_end]) {
                suffix_end += 1;
            }
            let suffix = src[end..suffix_end].trim_start_matches('_');
            if NUMERIC_SUFFIXES.contains(&suffix) && !(hex && suffix.starts_with('f')) {
                suffixes.push((end, suffix_end));
                i = suffix_end;
            }
            tokens.push(Token {
                kind: Kind::Number,
                start,
                end,
            });
        } else if is_ident_start(b) {
            while i < bytes.len() && is_ident_continue(bytes[i]) {
                i += 1;
            }
            tokens.push(Token {
                kind: Kind::Ident,
                start,
                end: i,
            });
        } else {
            let len = PUNCTUATION
                .iter()
                .find(|p| bytes[i..].starts_with(p.as_bytes()))
                .map_or_else(|| utf8_len(b), |p| p.len());
            i += len;
            tokens.push(Token {
                kind: Kind::Punct,
                start,
                end: i,
            });
        }
    }
    Tokens {
        src,
        tokens,
        suffixes,
    }
}

/// Whether `bytes`, which starts with `'`, starts with a character literal rather than a
/// lifetime.
fn is_char_literal(bytes: &[u8]) -> bool {
    match bytes.get(1) {
        Some(b'\\') => true,
        Some(&b) => {
            let len = utf8_len(b);
            bytes.get(1 + len) == Some(&b'\'')
        }
        None => false,
    }
}

fn utf8_len(first_byte: u8) -> usize {
    match first_byte {
        0xF0.. => 4,
        0xE0.. => 3,
        0xC0.. => 2,
        _ => 1,
    }
}

/// Whether `name` is a Rust numeric type, as used in numeric casts and literal suffixes.
pub(crate) fn is_numeric_type(name: &str) -> bool {
    NUMERIC_SUFFIXES.contains(&name)
}

/// Returns the identifiers in `src`, skipping comments and string literals.
pub(crate) fn identifiers(src: &str) -> impl Iterator<Item = &str> {
    let tokens = tokenize(src);
    tokens
        .tokens
        .into_iter()
        .filter(|t| t.kind == Kind::Ident)
        .map(move |t| &src[t.start..t.end])
}

/// Output buffer of [`rewrite`], with the tokens that have been blanked out.
struct Rewriter<'a> {
    tokens: &'a Tokens<'a>,
    out: Vec<u8>,
    skipped: Vec<bool>,
}

impl Rewriter<'_> {
    fn blank_bytes(&mut self, start: usize, end: usize) {
        for b in &mut self.out[start..end] {
            if !b.is_ascii_whitespace() {
                *b = b' ';
            }
        }
    }

    fn blank_token(&mut self, i: usize) {
        let t = self.tokens.tokens[i];
        self.blank_bytes(t.start, t.end);
    }

    /// Blanks tokens `first..end`, which must not contain unbalanced brackets, and excludes them
    /// from the remaining rewrites.
    fn blank_tokens(&mut self, first: usize, end: usize) {
        for i in first..end.min(self.tokens.tokens.len()) {
            self.blank_token(i);
            self.skipped[i] = true;
        }
    }

    /// Blanks the type annotations of the parameters in tokens `first..end`.
    fn strip_parameter_types(&mut self, first: usize, end: usize) {
        let mut i = first;
        while i < end {
            let param_end = self.tokens.find_unnested(i, &[","]).min(end);
            if let Some(colon) = (i..param_end).find(|&j| self.tokens.is(j, ":")) {
                self.blank_tokens(colon, param_end);
            }
            i = param_end + 1;
        }
    }

    /// Blanks a `-> Type` return annotation starting at token `arrow`, if there is one.
    fn strip_return_type(&mut self, arrow: usize) {
        if self.tokens.is(arrow, "->") {
            let body = self.tokens.find_unnested(arrow + 1, &["{"]);
            self.blank_tokens(arrow, body);
        }
    }
}

/// Rewrites the Rust syntax described in the [module documentation](self) into Rhai.
pub(crate) fn rewrite(src: &str) -> String {
    let tokens = tokenize(src);
    let n = tokens.tokens.len();
    let mut rw = Rewriter {
        tokens: &tokens,
        out: src.as_bytes().to_vec(),
        skipped: vec![false; n],
    };

    for &(start, end) in &tokens.suffixes {
        rw.blank_bytes(start, end);
    }

    // Tuples are found with a stack of open brackets; each entry records whether the bracket is
    // a parenthesis that starts an expression, and whether it contains a top-level comma.
    let mut brackets: Vec<(usize, bool, bool)> = Vec::new();
    let mut prev = None;
    for i in 0..n {
        if rw.skipped[i] {
            continue;
        }
        let t = tokens.tokens[i];
        let text = tokens.text(i);
        match (t.kind, text) {
            (Kind::Ident, "mut") => rw.blank_token(i),
            (Kind::Ident, "as")
                if tokens.is_ident(i + 1) && NUMERIC_SUFFIXES.contains(&tokens.text(i + 1)) =>
            {
                // `x as f64` becomes `x.f64()`, which fits because `as` and the type are
                // separated by at least one space.
                let ty = tokens.text(i + 1);
                let end = tokens.tokens[i + 1].end;
                rw.blank_tokens(i, i + 2);
                let call = format!(".{ty}()");
                rw.out[t.start..t.start + call.len()].copy_from_slice(call.as_bytes());
                debug_assert!(t.start + call.len() <= end, "the call fits in place");
            }
            (Kind::Punct, "&" | "&&") if tokens.expects_operand_after(prev) => rw.blank_token(i),
            (Kind::Ident, name)
                if (MACROS.contains(&name) || name == "vec")
                    && tokens.is(i + 1, "!")
                    && tokens.tokens[i + 1].start == t.end =>
            {
                if name == "vec" {
                    rw.blank_token(i);
                }
                rw.blank_tokens(i + 1, i + 2);
            }
            (Kind::Ident, "let" | "const") => {
                let mut name = i + 1;
                if tokens.is(name, "mut") {
                    name += 1;
                }
                if tokens.is_ident(name) && tokens.is(name + 1, ":") {
                    let end = tokens.find_unnested(name + 1, &["=", ";"]);
                    rw.blank_tokens(name + 1, end);
                }
            }
            (Kind::Ident, "fn") if tokens.is_ident(i + 1) => {
                let mut open = i + 2;
                if tokens.is(open, "<") {
                    let close = tokens.find_unnested(open + 1, &[">"]);
                    rw.blank_tokens(open, close + 1);
                    open = close + 1;
                }
                if tokens.is(open, "(") {
                    let close = tokens.matching_close(open);
                    rw.strip_parameter_types(open + 1, close);
                    rw.strip_return_type(close + 1);
                }
            }
            (Kind::Punct, "|") if tokens.expects_operand_after(prev) => {
                let close = tokens.find_unnested(i + 1, &["|"]);
                rw.strip_parameter_types(i + 1, close);
                rw.strip_return_type(close + 1);
                // The parameter list is not an expression, so skip past the closing `|`.
                for j in i + 1..=close.min(n - 1) {
                    rw.skipped[j] = true;
                }
            }
            (Kind::Ident, "for")
                if tokens.is(i + 1, "(")
                    && tokens.is_ident(i + 2)
                    && tokens.is(i + 3, ",")
                    && tokens.is_ident(i + 4)
                    && tokens.is(i + 5, ")")
                    && tokens.is(i + 6, "in") =>
            {
                let body = tokens.find_unnested(i + 7, &["{"]);
                if body >= i + 11
                    && tokens.is(body - 4, ".")
                    && tokens.is(body - 3, "enumerate")
                    && tokens.is(body - 2, "(")
                    && tokens.is(body - 1, ")")
                {
                    let (index, item) = (tokens.tokens[i + 2], tokens.tokens[i + 4]);
                    let swapped = [
                        &src[item.start..item.end],
                        &src[index.end..item.start],
                        &src[index.start..index.end],
                    ]
                    .concat();
                    rw.out[index.start..item.end].copy_from_slice(swapped.as_bytes());
                    rw.blank_tokens(body - 4, body);
                }
            }
            (Kind::Punct, "::")
                if prev.is_some_and(|p| {
                    tokens.is_ident(p)
                        && tokens.tokens[p].end == t.start
                        && !(p > 0 && tokens.is(p - 1, "::"))
                }) && tokens.is_ident(i + 1)
                    && tokens.tokens[i + 1].start == t.end
                    && tokens.is(i + 2, "(") =>
            {
                rw.out[t.start..t.end].copy_from_slice(NAMESPACE_SEPARATOR.as_bytes());
            }
            (Kind::Punct, "(") => {
                let starts_expression = tokens.expects_operand_after(prev)
                    // Rhai's `for (item, index) in ..` is not a tuple.
                    && !prev.is_some_and(|p| tokens.is(p, "for"));
                brackets.push((i, starts_expression, false));
            }
            (Kind::Punct, "[" | "{") => brackets.push((i, false, false)),
            (Kind::Punct, ",") => {
                if let Some(top) = brackets.last_mut() {
                    top.2 = true;
                }
            }
            (Kind::Punct, ")" | "]" | "}") => {
                if let Some((open, starts_expression, has_comma)) = brackets.pop()
                    && text == ")"
                    && starts_expression
                    && has_comma
                {
                    rw.out[tokens.tokens[open].start] = b'[';
                    rw.out[t.start] = b']';
                }
            }
            _ => {}
        }
        if !rw.skipped[i] {
            prev = Some(i);
        }
    }

    String::from_utf8(rw.out).expect("only ASCII bytes are replaced")
}

#[cfg(test)]
mod tests {
    use super::{identifiers, rewrite};

    #[track_caller]
    fn check(src: &str, expected: &str) {
        let rewritten = rewrite(src);
        assert_eq!(rewritten.len(), src.len(), "rewrite must preserve length");
        assert_eq!(rewritten, expected);
    }

    #[test]
    fn removes_mut_and_references() {
        check("let mut x = 1;", "let     x = 1;");
        check("ctx.fill(&draw);", "ctx.fill( draw);");
        check("f(&mut ctx, a & b, c && d)", "f(     ctx, a & b, c && d)");
        check("x = &&y;", "x =   y;");
    }

    #[test]
    fn removes_type_annotations() {
        check("let x: f64 = 1.0;", "let x      = 1.0;");
        check(
            "let v: Vec<(f64, f64)> = vec![(1.0, 2.0)];",
            "let v                  =     [[1.0, 2.0]];",
        );
        check(
            "fn petal(ctx: &mut RenderContext, angle: f64) -> f64 {",
            "fn petal(ctx                    , angle     )        {",
        );
        check("fn id<T>(x: T) -> T { x }", "fn id   (x   )      { x }");
        check("let f = |x: f64, y| x + y;", "let f = |x     , y| x + y;");
        check("const N: usize = 3;", "const N        = 3;");
    }

    #[test]
    fn converts_tuples_to_arrays() {
        check(
            "Affine::translate((10.0, 20.0))",
            "Affine__translate([10.0, 20.0])",
        );
        check(
            "Rect::from_points((3., 1.), (7., 4.))",
            "Rect__from_points([3., 1.], [7., 4.])",
        );
        check("let p = (1, (2, 3));", "let p = [1, [2, 3]];");
        check("f(a, b)", "f(a, b)");
        check("(a + b) * c", "(a + b) * c");
        check("for (x, i) in v {}", "for (x, i) in v {}");
    }

    #[test]
    fn converts_enumerate() {
        check(
            "for (i, color) in colors.iter().enumerate() {",
            "for (color, i) in colors.iter()             {",
        );
        check("for (x, i) in v.iter() {", "for (x, i) in v.iter() {");
    }

    #[test]
    fn removes_numeric_suffixes() {
        check("1.0_f64 + 2f32 + 3u8", "1.0     + 2    + 3  ");
        check("0xffu8", "0xff  ");
        check("0..10", "0..10");
        check("1.max(2)", "1.max(2)");
        check("1e-3f32", "1e-3   ");
    }

    #[test]
    fn converts_casts_to_calls() {
        check(
            "let t = i as f64 / n as f64;",
            "let t = i .f64() / n .f64();",
        );
        check("(x * 255.0) as u8", "(x * 255.0) .u8()");
        check("v.len() as usize", "v.len() .usize()");
        check("x as   i32", "x .i32()  ");
        check("x as char", "x as char");
    }

    #[test]
    fn converts_associated_function_calls() {
        check("Rect::new(0, 0, 1, 1)", "Rect__new(0, 0, 1, 1)");
        check("css::RED", "css::RED");
        check("f64::consts::PI", "f64::consts::PI");
        check("Mix::Multiply", "Mix::Multiply");
        check("std::f64::max(a, b)", "std::f64::max(a, b)");
    }

    #[test]
    fn handles_macros() {
        check(
            "println!(\"{}\", x); let v = vec![1, 2];",
            "println (\"{}\", x); let v =     [1, 2];",
        );
        check("format!(\"{x}\")", "format (\"{x}\")");
    }

    #[test]
    fn leaves_strings_and_comments_alone() {
        check(
            "// let mut x: f64 = &(1, 2);\nlet s = \"&mut (1, 2)\"; /* (a, b) */",
            "// let mut x: f64 = &(1, 2);\nlet s = \"&mut (1, 2)\"; /* (a, b) */",
        );
        check("let c = '('; let d = ','", "let c = '('; let d = ','");
    }

    #[test]
    fn preserves_non_ascii_text() {
        check(
            "let s = \"héllo\"; let mut x = 1;",
            "let s = \"héllo\"; let     x = 1;",
        );
    }

    #[test]
    fn finds_identifiers_outside_strings() {
        let ids: Vec<_> = identifiers("let t = time; // mouse\n\"frame\"").collect();
        assert_eq!(ids, ["let", "t", "time"]);
    }
}
