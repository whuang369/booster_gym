f=booster_gym

cd ../.. # cd just outside the repo
tar --exclude="chtc" \
    --exclude=".DS_Store" \
    --exclude=".gitignore" \
    --exclude=".venv" \
    --exclude=".python-version" \
    --exclude=".git" \
    --exclude=".idea" \
    -czvf ${f}.tar.gz $f

scp ${f}.tar.gz whuang369@ap2001.chtc.wisc.edu:/staging/whuang369
rm ${f}.tar.gz