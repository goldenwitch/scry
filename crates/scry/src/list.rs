//! `list`: every origin the corpus holds, with how old its material is — and
//! the verb that hands them back.
//!
//! The noun and the verb share this file for the reason `provenance` gives:
//! the vocabulary names the one after the other, and a second file would have
//! to be called something it does not say.
//!
//! Nothing new is decided by the verb. `store` already files one document per
//! origin under its canonical spelling and keeps the two facts about its age
//! at the front of the record; this is the walk that reads those facts and
//! nothing else. It fetches nothing, embeds nothing and writes nothing, so a
//! caller can ask what is held before deciding what to `add`.

use std::io;
use std::time::{Duration, SystemTime};

use crate::origin::Origin;
use crate::store::Store;

/// An [`Origin`] the corpus holds, the moment its document was read, and the
/// `ttl` given for it.
///
/// Whoever holds one judges the material's age with [`Listing::expired`], as
/// whoever holds a [`Provenance`](crate::Provenance) does. Nothing else does:
/// nothing is excluded from search, and nothing refetches itself.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Listing {
    origin: Origin,
    fetched_at: SystemTime,
    ttl: Duration,
}

trait ListVerb {
    fn list(&self) -> io::Result<Vec<Listing>>;
}

impl Listing {
    /// The listing of `origin`, whose document was read at `fetched_at` with
    /// this `ttl`.
    #[must_use]
    pub(crate) const fn new(origin: Origin, fetched_at: SystemTime, ttl: Duration) -> Self {
        Self {
            origin,
            fetched_at,
            ttl,
        }
    }

    /// The document's identity, spelled as every verb spells it.
    #[must_use]
    pub const fn origin(&self) -> &Origin {
        &self.origin
    }

    /// When the document was read.
    #[must_use]
    pub const fn fetched_at(&self) -> SystemTime {
        self.fetched_at
    }

    /// How long the material was said to stay good for.
    #[must_use]
    pub const fn ttl(&self) -> Duration {
        self.ttl
    }

    /// Whether `now` is past `fetched_at` plus `ttl`.
    ///
    /// The same projection [`Provenance::expired`](crate::Provenance::expired)
    /// answers with, over the same two facts, so a listing and a provenance of
    /// one document agree about its age at every `now`.
    #[must_use]
    pub fn expired(&self, now: SystemTime) -> bool {
        crate::provenance::expired(self.fetched_at, self.ttl, now)
    }
}

impl ListVerb for Store {
    fn list(&self) -> io::Result<Vec<Listing>> {
        let mut listings = self
            .ages()?
            .into_iter()
            .map(|(origin, fetched_at, ttl)| Listing::new(origin, fetched_at, ttl))
            .collect::<Vec<_>>();
        // The store files by the origin's spelling, which is already the
        // canonical order; sorting says so here rather than leaving the order
        // to a property of the table.
        listings.sort_by(|left, right| left.origin.cmp(&right.origin));
        Ok(listings)
    }
}

impl Store {
    /// Every origin the corpus holds, in canonical order, with when its
    /// document was read and the ttl given for it.
    ///
    /// A read and nothing more: no origin is fetched, nothing is embedded,
    /// and the store is not written, so listing does not refresh a document's
    /// `fetched_at` or `ttl`. An empty corpus lists as nothing.
    ///
    /// Nothing is judged about the age. `expired` is computed by whoever holds
    /// a [`Listing`], from the two facts in it, and this verb does not consult
    /// a clock.
    ///
    /// # Errors
    ///
    /// The disk, which is weather. The vocabulary gives `list` no refusal of
    /// its own.
    pub fn list(&self) -> io::Result<Vec<Listing>> {
        <Self as ListVerb>::list(self)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{Duration, SystemTime};

    use super::Listing;
    use crate::document::Document;
    use crate::origin::Origin;
    use crate::scaffold::{self, TTL, filed, halved, model, origin, store};
    use crate::store::Store;
    use crate::text::Text;

    /// A store of this test's own, emptied first so a rerun starts where the
    /// last one did.
    fn path(test: &str) -> PathBuf {
        scaffold::path(module_path!(), test)
    }

    fn listed(store: &Store) -> Vec<Listing> {
        match store.list() {
            Ok(listings) => listings,
            Err(error) => unreachable!("{error}"),
        }
    }

    /// A two-span document at `spelling`, read at `fetched_at` with `ttl`.
    fn aged(spelling: &str, fetched_at: SystemTime, ttl: Duration) -> Document {
        let text = Text::from("one two three four".to_owned());
        let half = text.len() / 2;
        let (Some(first), Some(second)) = (text.span(0, half), text.span(half, text.len())) else {
            unreachable!()
        };
        let Some(document) =
            Document::new(origin(spelling), text, fetched_at, ttl, vec![first, second])
        else {
            unreachable!()
        };
        document
    }

    #[test]
    fn an_empty_corpus_lists_as_nothing() {
        let store = store(&path("empty"), &model("test"));
        assert!(listed(&store).is_empty());
    }

    #[test]
    fn a_held_document_lists_with_its_own_age() {
        let model = model("test");
        let store = store(&path("one"), &model);
        let document = halved("a.md", "one two three four");
        filed(&store, &model, &document);
        assert_eq!(
            listed(&store),
            vec![Listing::new(
                document.origin().clone(),
                scaffold::fetched_at(),
                TTL
            )]
        );
    }

    #[test]
    fn origins_list_in_canonical_order_whatever_order_they_were_filed_in() {
        let model = model("test");
        let store = store(&path("order"), &model);
        for spelling in ["c.md", "a.md", "https://Example.COM/doc", "b.md"] {
            filed(&store, &model, &halved(spelling, "one two three four"));
        }
        let origins = listed(&store)
            .into_iter()
            .map(|listing| listing.origin().clone())
            .collect::<Vec<_>>();
        let mut expected = ["a.md", "b.md", "c.md", "https://example.com/doc"]
            .map(origin)
            .to_vec();
        expected.sort();
        assert_eq!(origins, expected);
    }

    #[test]
    fn each_origin_keeps_its_own_fetched_at_and_ttl() {
        let model = model("test");
        let store = store(&path("ages"), &model);
        let early = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000);
        let late = SystemTime::UNIX_EPOCH + Duration::from_secs(2_000);
        filed(&store, &model, &aged("a.md", early, Duration::ZERO));
        filed(&store, &model, &aged("b.md", late, Duration::from_secs(60)));
        let listings = listed(&store);
        assert_eq!(
            listings,
            vec![
                Listing::new(origin("a.md"), early, Duration::ZERO),
                Listing::new(origin("b.md"), late, Duration::from_secs(60)),
            ]
        );
        let now = late + Duration::from_secs(30);
        let expired = listings
            .iter()
            .map(|listing| listing.expired(now))
            .collect::<Vec<_>>();
        assert_eq!(expired, vec![true, false]);
    }

    #[test]
    fn a_replaced_document_lists_once_with_its_new_age() {
        let model = model("test");
        let store = store(&path("replaced"), &model);
        let first = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000);
        let second = SystemTime::UNIX_EPOCH + Duration::from_secs(5_000);
        filed(&store, &model, &aged("a.md", first, TTL));
        filed(&store, &model, &aged("a.md", second, Duration::ZERO));
        assert_eq!(
            listed(&store),
            vec![Listing::new(origin("a.md"), second, Duration::ZERO)]
        );
    }

    #[test]
    fn a_deleted_document_is_not_listed() {
        let model = model("test");
        let store = store(&path("deleted"), &model);
        filed(&store, &model, &halved("a.md", "one two three four"));
        filed(&store, &model, &halved("b.md", "five six seven eight"));
        let Ok(()) = store.delete(&origin("a.md")) else {
            unreachable!()
        };
        let origins = listed(&store)
            .into_iter()
            .map(|listing| listing.origin().clone())
            .collect::<Vec<_>>();
        assert_eq!(origins, vec![origin("b.md")]);
    }

    /// Listing is a read: the file holds the same bytes before and after, and
    /// asking twice answers the same thing.
    #[test]
    fn listing_writes_nothing() {
        let model = model("test");
        let path = path("read-only");
        let store = store(&path, &model);
        filed(&store, &model, &halved("a.md", "one two three four"));
        let Ok(before) = fs::read(&path) else {
            unreachable!()
        };
        let first = listed(&store);
        let second = listed(&store);
        let Ok(after) = fs::read(&path) else {
            unreachable!()
        };
        assert_eq!(first, second);
        assert_eq!(before, after);
    }

    /// The origins the listing names are ones every other verb reaches the
    /// same document by.
    #[test]
    fn a_listed_origin_reaches_the_document_it_names() {
        let model = model("test");
        let store = store(&path("reaches"), &model);
        let document = halved("a.md", "one two three four");
        filed(&store, &model, &document);
        let listings = listed(&store);
        let Some(listing) = listings.first() else {
            unreachable!()
        };
        let Some(reparsed) = Origin::parse(&listing.origin().to_string()) else {
            unreachable!()
        };
        assert_eq!(&reparsed, document.origin());
        assert_eq!(scaffold::held(&store, &reparsed).as_ref(), Some(&document));
    }

    #[test]
    fn a_listing_and_a_provenance_agree_about_expiry() {
        let fetched_at = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
        let listing = Listing::new(origin("a.md"), fetched_at, Duration::from_secs(60));
        assert!(!listing.expired(fetched_at + Duration::from_secs(60)));
        assert!(listing.expired(fetched_at + Duration::from_secs(61)));
        assert!(!listing.expired(fetched_at - Duration::from_secs(1)));
        let forever = Listing::new(origin("a.md"), fetched_at, Duration::MAX);
        assert!(!forever.expired(fetched_at + Duration::from_secs(1_000_000)));
    }
}
