# NEPSE Data Notes

- Holiday rows repeat the last close with zero volume — the loader keeps
  them but features computed on volume must guard against zeros.
- Closing prices sometimes carry thousands separators; strip before cast.
- Symbols are per-file, not per-row: one CSV per listed company.
- The `Date` column is AD; Nepali fiscal-year grouping needs the BS
  converter (fiscal year runs Shrawan 1 to Ashadh end).
