git tag -a v2.7b16 -m "nanovisQ_SW_v2.7b16 (2026-12-18)"
git push origin v2.7b16
git tag -l --sort=taggerdate > tags.txt
call filter_yanked_tags
REM move 'tags.txt' to 'dist' folder
pause