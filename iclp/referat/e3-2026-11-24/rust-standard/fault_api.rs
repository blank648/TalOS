pub fn inject(client: &aegis_shield::Client) {
    client.enable_expiry_fault();
}
