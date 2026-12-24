//! Compact little-endian binary codec for storage metadata payloads and [`Literal`] values.

use crate::error::{StorageError, StorageResult};
use crate::value::Literal;

const LITERAL_NONE: u8 = 0;
const LITERAL_INT32: u8 = 1;
const LITERAL_INT64: u8 = 2;
const LITERAL_UTF8: u8 = 3;
const LITERAL_DATE32: u8 = 4;
const LITERAL_DECIMAL128: u8 = 5;
const LITERAL_TIMESTAMP_NANOS: u8 = 6;

pub(crate) struct PayloadWriter {
    bytes: Vec<u8>,
}

impl PayloadWriter {
    pub(crate) fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    pub(crate) fn write_u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn write_i8(&mut self, value: i8) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write_u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write_u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn write_i32(&mut self, value: i32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn write_i64(&mut self, value: i64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn write_i128(&mut self, value: i128) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn write_raw(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) -> StorageResult<()> {
        let len = u32::try_from(bytes.len())
            .map_err(|_| StorageError::Internal("binary field exceeds u32 length".into()))?;
        self.write_u32(len);
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    pub(crate) fn write_str(&mut self, value: &str) -> StorageResult<()> {
        self.write_bytes(value.as_bytes())
    }

    pub(crate) fn write_list<T>(
        &mut self,
        items: &[T],
        mut write_item: impl FnMut(&mut Self, &T) -> StorageResult<()>,
    ) -> StorageResult<()> {
        let count = u32::try_from(items.len())
            .map_err(|_| StorageError::Internal("binary list exceeds u32 length".into()))?;
        self.write_u32(count);
        for item in items {
            write_item(self, item)?;
        }
        Ok(())
    }

    pub(crate) fn write_opt_literal(&mut self, literal: Option<&Literal>) -> StorageResult<()> {
        match literal {
            None => self.write_u8(LITERAL_NONE),
            Some(Literal::Int32(v)) => {
                self.write_u8(LITERAL_INT32);
                self.write_i32(*v);
            }
            Some(Literal::Int64(v)) => {
                self.write_u8(LITERAL_INT64);
                self.write_i64(*v);
            }
            Some(Literal::Utf8(s)) => {
                self.write_u8(LITERAL_UTF8);
                self.write_str(s)?;
            }
            Some(Literal::Date32(days)) => {
                self.write_u8(LITERAL_DATE32);
                self.write_i32(*days);
            }
            Some(Literal::Decimal128 {
                value,
                precision,
                scale,
            }) => {
                self.write_u8(LITERAL_DECIMAL128);
                self.write_i128(*value);
                self.write_u8(*precision);
                self.write_i8(*scale);
            }
            Some(Literal::TimestampNanos(nanos)) => {
                self.write_u8(LITERAL_TIMESTAMP_NANOS);
                self.write_i64(*nanos);
            }
        }
        Ok(())
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

pub(crate) struct PayloadReader<'a> {
    remaining: &'a [u8],
}

impl<'a> PayloadReader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { remaining: bytes }
    }

    fn take(&mut self, len: usize) -> StorageResult<&'a [u8]> {
        let (head, tail) = self
            .remaining
            .split_at_checked(len)
            .ok_or_else(|| StorageError::Internal("truncated binary payload".into()))?;
        self.remaining = tail;
        Ok(head)
    }

    pub(crate) fn read_exact<const N: usize>(&mut self) -> StorageResult<[u8; N]> {
        let (&chunk, tail) = self
            .remaining
            .split_first_chunk::<N>()
            .ok_or_else(|| StorageError::Internal("truncated binary payload".into()))?;
        self.remaining = tail;
        Ok(chunk)
    }

    pub(crate) fn read_u8(&mut self) -> StorageResult<u8> {
        Ok(self.read_exact::<1>()?[0])
    }

    fn read_i8(&mut self) -> StorageResult<i8> {
        Ok(i8::from_le_bytes(self.read_exact::<1>()?))
    }

    pub(crate) fn read_u32(&mut self) -> StorageResult<u32> {
        Ok(u32::from_le_bytes(self.read_exact::<4>()?))
    }

    pub(crate) fn read_u64(&mut self) -> StorageResult<u64> {
        Ok(u64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_i32(&mut self) -> StorageResult<i32> {
        Ok(i32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn read_i64(&mut self) -> StorageResult<i64> {
        Ok(i64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_i128(&mut self) -> StorageResult<i128> {
        Ok(i128::from_le_bytes(self.read_exact::<16>()?))
    }

    pub(crate) fn read_bytes(&mut self) -> StorageResult<&'a [u8]> {
        let len = self.read_u32()? as usize;
        self.take(len)
    }

    pub(crate) fn read_str(&mut self) -> StorageResult<String> {
        let bytes = self.read_bytes()?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| StorageError::Internal("invalid utf-8 in binary payload".into()))
    }

    pub(crate) fn read_list<T>(
        &mut self,
        mut read_item: impl FnMut(&mut Self) -> StorageResult<T>,
    ) -> StorageResult<Vec<T>> {
        let count = self.read_u32()? as usize;
        let mut items = Vec::with_capacity(count.min(self.remaining.len()));
        for _ in 0..count {
            items.push(read_item(self)?);
        }
        Ok(items)
    }

    pub(crate) fn read_opt_literal(&mut self) -> StorageResult<Option<Literal>> {
        match self.read_u8()? {
            LITERAL_NONE => Ok(None),
            LITERAL_INT32 => Ok(Some(Literal::Int32(self.read_i32()?))),
            LITERAL_INT64 => Ok(Some(Literal::Int64(self.read_i64()?))),
            LITERAL_UTF8 => Ok(Some(Literal::Utf8(self.read_str()?))),
            LITERAL_DATE32 => Ok(Some(Literal::Date32(self.read_i32()?))),
            LITERAL_DECIMAL128 => Ok(Some(Literal::Decimal128 {
                value: self.read_i128()?,
                precision: self.read_u8()?,
                scale: self.read_i8()?,
            })),
            LITERAL_TIMESTAMP_NANOS => Ok(Some(Literal::TimestampNanos(self.read_i64()?))),
            tag => Err(StorageError::Internal(format!(
                "invalid literal tag in binary payload: {tag}"
            ))),
        }
    }

    pub(crate) fn finish(self) -> StorageResult<()> {
        if !self.remaining.is_empty() {
            return Err(StorageError::Internal(
                "unexpected trailing bytes in binary payload".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_all_optional_literal_variants() {
        let values = [
            None,
            Some(Literal::Int32(-42)),
            Some(Literal::Int64(9_000_000_000)),
            Some(Literal::Utf8("AAPL".into())),
            Some(Literal::Date32(19_500)),
            Some(Literal::Decimal128 {
                value: -12_345,
                precision: 15,
                scale: 2,
            }),
            Some(Literal::TimestampNanos(-1_000)),
        ];

        let mut writer = PayloadWriter::new();
        writer
            .write_list(&values, |w, lit| w.write_opt_literal(lit.as_ref()))
            .unwrap();
        let bytes = writer.into_bytes();

        let mut reader = PayloadReader::new(&bytes);
        let decoded = reader.read_list(PayloadReader::read_opt_literal).unwrap();
        reader.finish().unwrap();

        assert_eq!(decoded.len(), values.len());
        assert!(decoded[0].is_none());
        assert!(matches!(decoded[1], Some(Literal::Int32(-42))));
        assert!(matches!(decoded[2], Some(Literal::Int64(9_000_000_000))));
        assert!(matches!(decoded[3], Some(Literal::Utf8(ref s)) if s == "AAPL"));
        assert!(matches!(decoded[4], Some(Literal::Date32(19_500))));
        assert!(matches!(
            decoded[5],
            Some(Literal::Decimal128 {
                value: -12_345,
                precision: 15,
                scale: 2
            })
        ));
        assert!(matches!(decoded[6], Some(Literal::TimestampNanos(-1_000))));
    }

    #[test]
    fn rejects_invalid_tag_truncation_and_trailing_bytes() {
        let mut bad_tag = PayloadReader::new(&[99]);
        assert!(matches!(
            bad_tag.read_opt_literal(),
            Err(StorageError::Internal(_))
        ));

        let mut truncated = PayloadReader::new(&[LITERAL_INT64, 1, 2, 3]);
        assert!(matches!(
            truncated.read_opt_literal(),
            Err(StorageError::Internal(_))
        ));

        let mut trailing = PayloadReader::new(&[LITERAL_NONE, 0]);
        assert!(trailing.read_opt_literal().unwrap().is_none());
        assert!(matches!(trailing.finish(), Err(StorageError::Internal(_))));

        let mut bad_utf8 = PayloadWriter::new();
        bad_utf8.write_bytes(&[0xFF, 0xFE]).unwrap();
        let bad_utf8_bytes = bad_utf8.into_bytes();
        let mut reader = PayloadReader::new(&bad_utf8_bytes);
        assert!(matches!(reader.read_str(), Err(StorageError::Internal(_))));

        let mut bad_list = PayloadWriter::new();
        bad_list.write_u32(u32::MAX);
        let bad_list_bytes = bad_list.into_bytes();
        let mut reader = PayloadReader::new(&bad_list_bytes);
        assert!(matches!(
            reader.read_list(PayloadReader::read_u8),
            Err(StorageError::Internal(_))
        ));
    }
}
