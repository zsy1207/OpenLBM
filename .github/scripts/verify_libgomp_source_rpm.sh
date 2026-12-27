#!/bin/bash
# Run only inside the exact official pinned AlmaLinux-based manylinux image.
set -euo pipefail
cd /source
rpm_name=gcc-8.5.0-26.el8_10.alma.1.src.rpm
source_url="https://ftp.gwdg.de/pub/linux/almalinux-vault/8/BaseOS/Source/Packages/${rpm_name}"
expected_sha=0911864c260a75ae030f3144616e7e5e1359e04ce1c9730ab83906486e3bc79f
fingerprint=BC5EDDCADF502C077F1582882AE81E8ACED7258B
# The public key fingerprint comes from https://almalinux.org/security/ .
# Verify the key already installed in the pinned build image, not any key downloaded with source.
gpg_command=$(command -v gpg || command -v gpg2)
GNUPGHOME=$(mktemp -d)
export GNUPGHOME
key_found=false
for key in /etc/pki/rpm-gpg/RPM-GPG-KEY-AlmaLinux*; do
    [[ -f "$key" ]] || continue
    if "$gpg_command" --batch --with-colons --show-keys "$key" | awk -F: '$1 == "fpr" {print $10}' | grep -Fx "$fingerprint" >/dev/null; then
        key_found=true
        printf 'Trusted installed AlmaLinux signing key: %s, fingerprint %s\n' "$key" "$fingerprint"
    fi
done
"$key_found"
test ! -e "$rpm_name"
curl --fail --location --proto '=https' --proto-redir '=https' --retry 2 --max-time 240 --output "$rpm_name" "$source_url"
printf '%s  %s\n' "$expected_sha" "$rpm_name" > SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
rpmkeys --checksig --verbose "$rpm_name" | tee rpm-signature.log
grep -Eiq 'key ID ced7258b: OK' rpm-signature.log
rpm -qp --queryformat '%{NAME}|%{VERSION}|%{RELEASE}|%{SOURCEPACKAGE}\n' "$rpm_name" | tee source-rpm-metadata.txt
grep -Fxq 'gcc|8.5.0|26.el8_10.alma.1|1' source-rpm-metadata.txt
# Source-package identity is the signed SOURCEPACKAGE flag; ARCH is x86_64 in this exact SRPM.
rpm -qp --queryformat 'ARCH=%{ARCH}\n' "$rpm_name" | tee -a source-rpm-metadata.txt
printf '%s\n%s\n' "$source_url" "$fingerprint" > source-provenance.txt
