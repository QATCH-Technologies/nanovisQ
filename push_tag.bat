git tag -a v2.7b14 -m "nanovisQ_SW_v2.7b14 (2026-12-11)"
git push origin v2.7b14
git tag -l --sort=taggerdate > tags.txt
call filter_yanked_tags
REM move 'tags.txt' to 'dist' folder
pause