// SPDX-License-Identifier: MIT
//! Structured non-`'static` future concurrency (`join`, `try_join`, `try_join!`).

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

/// Future returned by [`join`].
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct Join2<A: Future, B: Future> {
    a: A,
    b: B,
    out_a: Option<A::Output>,
    out_b: Option<B::Output>,
}

impl<A: Future, B: Future> Future for Join2<A, B> {
    type Output = (A::Output, B::Output);

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: `a` and `b` remain pinned in place; `out_a` and `out_b` are only moved after `Ready`.
        let this = unsafe { self.get_unchecked_mut() };
        if this.out_a.is_none() {
            // SAFETY: `this.a` is structurally pinned inside `Self`.
            let pin_a = unsafe { Pin::new_unchecked(&mut this.a) };
            if let Poll::Ready(val) = pin_a.poll(cx) {
                this.out_a = Some(val);
            }
        }
        if this.out_b.is_none() {
            // SAFETY: `this.b` is structurally pinned inside `Self`.
            let pin_b = unsafe { Pin::new_unchecked(&mut this.b) };
            if let Poll::Ready(val) = pin_b.poll(cx) {
                this.out_b = Some(val);
            }
        }
        if this.out_a.is_some() && this.out_b.is_some() {
            let a = this.out_a.take().expect("checked is_some");
            let b = this.out_b.take().expect("checked is_some");
            Poll::Ready((a, b))
        } else {
            Poll::Pending
        }
    }
}

/// Polls `a` and `b` concurrently on the caller's structured stack frame without `'static`.
pub fn join<A: Future, B: Future>(a: A, b: B) -> Join2<A, B> {
    Join2 {
        a,
        b,
        out_a: None,
        out_b: None,
    }
}

/// Future returned by [`try_join`], short-circuiting and dropping sibling futures on first `Err`.
#[derive(Debug)]
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct TryJoin2<A, B, TA, TB> {
    a: A,
    b: B,
    out_a: Option<TA>,
    out_b: Option<TB>,
}

impl<A, B, TA, TB, E> Future for TryJoin2<A, B, TA, TB>
where
    A: Future<Output = core::result::Result<TA, E>>,
    B: Future<Output = core::result::Result<TB, E>>,
{
    type Output = core::result::Result<(TA, TB), E>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: `a` and `b` are structurally pinned inside `Self`.
        let this = unsafe { self.get_unchecked_mut() };
        if this.out_a.is_none() {
            // SAFETY: `this.a` never moves while `Self` is pinned.
            let pin_a = unsafe { Pin::new_unchecked(&mut this.a) };
            match pin_a.poll(cx) {
                Poll::Ready(Ok(v)) => this.out_a = Some(v),
                Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
                Poll::Pending => {}
            }
        }
        if this.out_b.is_none() {
            // SAFETY: `this.b` never moves while `Self` is pinned.
            let pin_b = unsafe { Pin::new_unchecked(&mut this.b) };
            match pin_b.poll(cx) {
                Poll::Ready(Ok(v)) => this.out_b = Some(v),
                Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
                Poll::Pending => {}
            }
        }
        if this.out_a.is_some() && this.out_b.is_some() {
            let a = this.out_a.take().expect("checked is_some");
            let b = this.out_b.take().expect("checked is_some");
            Poll::Ready(Ok((a, b)))
        } else {
            Poll::Pending
        }
    }
}

/// Structured fallible join cancelling the sibling future as soon as either branch errors.
pub fn try_join<A, B, TA, TB, E>(a: A, b: B) -> TryJoin2<A, B, TA, TB>
where
    A: Future<Output = core::result::Result<TA, E>>,
    B: Future<Output = core::result::Result<TB, E>>,
{
    TryJoin2 {
        a,
        b,
        out_a: None,
        out_b: None,
    }
}

/// Variadic structured fallible join supporting non-`'static` stack borrows.
#[macro_export]
macro_rules! try_join {
    ($a:expr, $b:expr $(,)?) => {
        $crate::future::try_join($a, $b)
    };
    ($a:expr, $b:expr, $($rest:expr),+ $(,)?) => {
        async {
            let (first, tail) = $crate::future::try_join($a, $crate::try_join!($b, $($rest),+)).await?;
            Ok($crate::future::prepend_tuple(first, tail))
        }
    };
}

/// Tuple flattening helper used by [`try_join!`] for 3–4 branches.
#[doc(hidden)]
pub trait PrependTuple<Head> {
    type Out;
    fn prepend(self, head: Head) -> Self::Out;
}

impl<H, A, B> PrependTuple<H> for (A, B) {
    type Out = (H, A, B);
    fn prepend(self, head: H) -> Self::Out {
        (head, self.0, self.1)
    }
}

impl<H, A, B, C> PrependTuple<H> for (A, B, C) {
    type Out = (H, A, B, C);
    fn prepend(self, head: H) -> Self::Out {
        (head, self.0, self.1, self.2)
    }
}

#[doc(hidden)]
pub fn prepend_tuple<H, T: PrependTuple<H>>(head: H, tail: T) -> T::Out {
    tail.prepend(head)
}
