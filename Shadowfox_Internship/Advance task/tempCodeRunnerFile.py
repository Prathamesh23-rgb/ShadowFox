# For Bali Tourism Dataset: combine 'nama', 'kategori', and 'kabupaten_kota'
bali_df['combined_text'] = (
    bali_df['nama'].astype(str) + " - " +
    bali_df['kategori'].astype(str) + " - " +
    bali_df['kabupaten_kota'].astype(str)
)

# For Tourism Dataset: make descriptive strings
tourism_df['combined_text'] = tourism_df.apply(
    lambda row: f"{row['Location']} in {row['Country']} is a {row['Category']} destination visited by {row['Visitors']} people, rated {row['Rating']}.",
    axis=1
)
