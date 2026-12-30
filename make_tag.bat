@ECHO OFF
title Tag QATCH nanovisQ software

REM call tagger
py tagger.py %*
if not defined GITHUB_ACTIONS PAUSE